# Working in this repository

slm is a research project: a language model of about 1M base weights (Python, PyTorch) that thinks in a loop, keeps memory as weight offsets and reads and writes files through its own harness. [docs/PROJECT.md](docs/PROJECT.md) has the layout and the invariants; [README.md](README.md) is the description and how to use it. Test results are in [docs/RESULTS.md](docs/RESULTS.md), which is long: search it and read the part you need, never the whole.

## Project records come first

The plan, tasks, decisions, the user's standing rules, notes, experiments, background processes and the journal are kept with `tools/pm.sh` ([project records](docs/PM.md)), not in Markdown files.

- Start every session, and every restart or compaction, with `tools/pm.sh resume --logs 3`. Run `tools/pm.sh brief` once per session for the command card.
- Before proposing or changing direction, search what is settled: `tools/pm.sh grep PATTERN -k decision,rule`. Repository searches cannot reach the records. Never read or edit the store or `.pm-records` directly.
- Record as you go, because sessions end without warning: a task on each launch, report and pause; a decision when it is made; each training or test run as an `exp` with the path of its results; each background process you keep as a `proc`; in the `plan` document the phase and the exact resume steps.
- Whose decision it is matters. A decision of the user's is `--by user`, dated, with their words verbatim; one of yours is `--by main` (or your agent name). Keep "my reading" labels, and never turn a paraphrase into a quote. Never silently contradict an accepted decision: add a new one with `--supersedes` or `--amends`.
- Run `tools/pm.sh backup` at every milestone. It commits `.pm-records` and nothing else. There is no remote, so the records exist only on this disk.
- Keep what a session reads by itself sparse (the user, 2026-11-18, rule R018): this file, the plan, the memory index and the README hold what is in force and in flight, in few words. A result goes into its note and into `docs/RESULTS.md`. When a plan item ends it is removed, not moved to a history block (`tools/pm.sh show plan --history` keeps it); tasks, experiments and processes are closed in the records when they end; open problems nobody is working on go to the backlog note (`tools/pm.sh ls note --tag backlog`).
- Records from before 2026-11-16 15:00 were imported from `STATE.md` and the auto-memory files (`tools/pm.sh show user-words`); `docs/archive/STATE-2026-11-16.md` is kept for reference only.

## Commands

- `OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q tests`: the project's tests, CPU only, about 10 seconds.
- `tools/ci.sh quick`: the gate: checks the records tooling, then runs the tests above (configured in `agent-base.json`). A summary goes to `build/ci/`, full logs to `build/logs/`.
- `tools/q.sh <command> [args...]`: run a command with a complete log and a bounded console result.
- `tools/setup.sh`: read-only check of prerequisites.
- `tools/pm.sh <command>`: the project records.

Training, scoring and diagnostics are `train.py`, `evaluate.py`, `hops.py`, `probe.py`, `tell.py`, `chat.py` and the scripts in `runs/diag/` (see the README's "Use"). They take minutes to hours and use the GPU: they are never part of the gate.

## The machine and the user's standing rules

`tools/pm.sh resume` prints the rules in force; `tools/pm.sh show R001` gives one with the user's words. In short:

- Never launch the Workflow tool without the user's explicit approval for that specific run.
- The machine is shared with the user's other sessions: 15 GB of host RAM and one RTX 4080 (16 GB). Check `free -m`, `nvidia-smi` and `ps` before anything heavy; stay under `train.py --gpu-gb 12` (D298); one local training at a time; compile with one worker; score on the CPU with `OMP_NUM_THREADS=4`. Details: `tools/pm.sh show environment`.
- Colab first while a runtime is connected, the local GPU only when it is not. Never print or share the Colab connect link or its token; ask before uploading project data. Details: `tools/pm.sh show colab`.
- Short test runs judged by the relevant probe; never call a difference noise without a measured spread (about 2 points overall, 10 or more on one task between two seeds).
- About 1M base weights is a target to stay close to, not a cap; only base weights count. State the count when it changes.

## Changes and ownership

Follow the user's current scope and existing authorization. Make ordinary, reversible implementation decisions and complete the work. Explain concrete blockers rather than adding routine confirmation steps. Anything sent outside this machine (uploads to Drive or Colab, messages) needs the user's authorization.

Do not edit `slm/tasks.py`, `evaluate.py`, or a shell script that is running, while a run that imports or executes them has not finished scoring; launch long runs from a frozen copy of the code. `runs/` and `data/` hold checkpoints, logs and corpora: add to them, never delete or overwrite another run's files.

The main session may delegate when appropriate and authorized. Workers do their own assigned work, write only the records their brief assigns, and return a handoff if the work exceeds their scope; they do not launch nested agents. Each brief states responsibilities and concurrent work.

## Git and commit messages

The repository is local, with no remote. Committed so far: the project-base tooling (`tools/`, `tests/base/`), these instructions, `docs/`, `agent-base.json` and `.pm-records`. The project's own code, tests, `README.md`, `pyproject.toml` and `.gitignore` are committed too (the user, 2026-11-16, 15:56: "Commit files"). Under `runs/`, which is ignored, the run scripts (`runs/*.sh`), the diagnostics (`runs/diag/*.py`) and the result summaries and patches of the tests (`runs/diag/chain-and/`, `runs/diag/pointer/`, `runs/speed/product/`, `runs/speed/push21/`) are tracked by name: add a new one with `git add -f PATH`. Checkpoints, logs and data are never committed. `.gitignore` is the project's own; further excludes (`runs/`, `data/`, `sets/`, `sandbox/`, `*.pt`, `build/` and more) are in `.git/info/exclude`.

An adopted change is committed with its adoption, once the checks and the gate pass (the user, 2026-11-18, 23:08: "Adopt means commit"; rule R017). An experiment under test is not adopted: it stays in its frozen copy, uncommitted.

Stage named paths only: never `git add -A` or `git add .`. Do not add `Claude-Session` URLs, AI `Co-authored-by` trailers, or generated-by taglines to commit messages. Use a normal summary and relevant body.

## Navigation, verification and completion

For structural questions, use codebase-memory when it is available (it indexes this working tree; no identifier is set in `agent-base.json`). Verify negative or exhaustive conclusions with `rg`. Outline large files and read the relevant sections.

Run the checks relevant to the change and the quick gate. Report what changed, the evidence and the remaining limitations. Measure performance over repeated laps and say which were disturbed by other work on the card. Stop processes you started unless the user asked to keep them, and record kept ones as `proc`. For an interrupted substantial task, write a concise handoff with [the template](docs/templates/handoff.md) and record it with `tools/pm.sh add note ... --tag handoff`.
