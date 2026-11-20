# Colab pack of 20 November 2026

Made by o-colab for the main session. The user asked at about 08:55 for "a fresh upload package with all you need", and
later for the speed laps to be run "with all current speed improvements" (D132, D133). With it the runtime can:
- make test runs as `runs/diag/size-six.sh` makes them at home;
- time current code with laps.

Both go through a queue of its own, `chain10.sh`, which runs after the stored queue `chain9.sh` (runs/colab/next/) and
never touches it.

## Archives (Drive "Colab Notebooks/data/", both stay there; `ARCHIVES.txt` here)

| Archive | Bytes | md5 | Files | Check list |
|---|---|---|---|---|
| `slm_pack_2026-11-20.tar.gz` (base, frozen) | 18,422,390 | 0cdfca554a6d24cc6aed6e87045cbf35 | 242 | MANIFEST.md5 (`MANIFEST.txt`) |
| `slm_delta1_2026-11-20.tar.gz` | 15,906,897 | c1b94f80cdb7b7d515cfb41c2f33175d | 33 | MANIFEST-d1.md5 (`MANIFEST-d1.txt`) |

Everything is under `pack-2026-11-20/` and unpacks into `/content/slmx/pack-2026-11-20/`.

The base archive holds:
- the frozen code folders, without `__pycache__` and `.pytest_cache`: code-cot3ds, code-cot5b, code-cot4b and code-cot5,
  each with its code-t1-* and code-t1-rec1-* copies;
- `colab_w4.sh`, `chain10.sh` and `chain10.list.orig` (every line commented out);
- `laps.sh`, `diag/reach.py`, `diag/unseen.py` and `words/8193-plural.txt`;
- `runs/exp-mx8-sw` (model.pt, vocab.pt and optim.pt).

Delta d1 holds:
- `code-tree-4c563b7`: `git archive 4c563b7` of the files a run imports, with build/es1/graphs_check.py and prof_step.py
  from the working copy. In prof_step.py the default of SLM_ROOT is made /content/slmx; see its FROZEN note;
- `runs/exp-mx8-cot2` and `diag/laps_bytype.py`;
- `laps.sh`, which replaces the base's: `first:`, `all:`, the graphs and then jobs, results to Drive laps/;
- `graphs.sh`, `then.sh`, `unpack.sh` and `queue.sh`;
- `chain10.list.d1`, the lap lines, commented out.

Not inside:
- The mixed text, which is on Drive already as `e2e_out/slm/text/mix1-train.txt.gz`. On 20 November I checked with
  rclone that its Drive md5 (c2d13256...) is that of the home `data/mix/mix1-train.txt.gz`, and that the home gz unpacks
  to md5 8022ce58a939bc39ec07baa0ed18ab08, which matches both the home text and mix1.manifest.json. `unpack.sh` checks
  the gz on Drive, and `chain10.sh` stops if the unpacked text's md5 differs.
- The stories, which come from the restore cell.
- Code frozen later (code-cot3e, cot3es, cot3dk, cot7...), which goes into a delta.

## Steps (the main session pastes the cells; each is emptied after use; `unpack_cell.py` is the first, base-only cell, superseded)

1. Run the restore cell.
2. Paste `cell_unpack.py` (31 lines) into the scratch cell. It checks each archive on Drive by md5 and unpacks each one
   once, in order; a marker `.unpacked-<md5>` keeps it from unpacking again. Then it runs `unpack.sh`, which:
   - checks every file against all the check lists (a later delta's file stands for an earlier one's);
   - puts `chain10.list` in place: the queue's last copy on Drive, else `chain10.list.orig`;
   - adds the commented lines of each `chain10.list.dN` once;
   - checks the mixed text on Drive;
   - starts chain10.sh only when a line is to run, nothing else runs (chain*.sh, colab_w*.sh, train.py) and chain10.sh
     is not already running.

   It is safe to run while chain10 runs.
3. To queue jobs: `!sh /content/slmx/pack-2026-11-20/queue.sh NAME...`, or `queue_cell.py` with RUN filled in. It
   uncomments those lines, copies the list to Drive, and starts chain10.sh if it is not running. Before every job,
   chain10.sh waits for chain9.sh, colab_w*.sh and any train.py to end.
4. Pull the results as usual (`rclone copy gdrive:slm ...`). They are in:
   - `exp-mxc-*`: the runs and their logs;
   - `laps/<name>/`: the laps;
   - `pack-2026-11-20/`: the list and chain10.out.

To stop chain9 cleanly, kill chain9.sh first, then colab_w3.sh, then train.py. Killed the other way round, chain9 would
start its next job. The cell was sent to the main session on 20 November.

## Lines of chain10.list

    n NAME CODE EVAL EVAL-REC1 [first-stage options] :: [second-stage options]     one run as size-six.sh (colab_w4.sh)
    lap NAME STEPS [first:RUN] [all:OPT,OPT] LABEL:FOLDER[:OPT,OPT] ...           laps (laps.sh), from runs/RUN (default exp-mx8-sw)
    lap NAME graphs                                                                 the --compile-graphs check (graphs.sh)
    lap NAME then                                                                   the --then timing (then.sh)
    wait NAME SECONDS

The lines are ready but commented out:
- base: `exp-mxc-cot2` (control), `exp-mxc-cot3e` (needs the cot3es delta), `exp-mxc-cot2m`, `exp-mxc-cot4u`, and
  `exp-mxc-cot3c` (o-colab's addition);
- d1: `laps-graphs`, `laps-stack`, `laps-tree` and `laps-then` (o-sp2's list, build/lapsB/colab-laps.txt).

Notes on the jobs:
- `colab_w4.sh` checks that CODE's slm/model.py is also in both scoring folders. It does not give `--gpu-gb`, so
  train.py's default applies, as in colab_w3.sh.
- The "graphs" label of laps-tree is left out until laps-graphs has passed. Passing means .graphs-ok exists: every
  "worst abs" with the switch is at most the floor's, and no more losses differ than in the floor.
- then.sh runs one process (`--then`) and two processes in the order A B A B: first each with an empty compile cache of
  its own, then with that cache.

## A runtime that ends

Every 2 minutes a run's folder and log go to Drive `e2e_out/slm/NAME`. Its last whole checkpoint goes to `NAME/ck/`, with
ck.md5 written last, and only when optim.pt is not older than model.pt and neither changed during the copy.

On the next runtime:
- A cut first stage carries on from that checkpoint with `--resume --start-step`, as exp-one8.sh does at home.
- A cut second stage starts again from the first stage's model, because train.py reads `--start-step` as a run with a
  curriculum.
- A trained stage (.trained) is taken back from Drive; a scored run is skipped.
- A cut lap job starts again.

## A delta (code frozen later)

    sh runs/colab/pack-2026-11-20/make_pack.sh /mnt/c/.../slm_delta2_2026-11-20.tar.gz d2 +cot3es +cot3e +cot3dk

Items it takes:
- `+NAME`: the three folders code-NAME, code-t1-NAME and code-t1-rec1-NAME, each of which must hold FROZEN;
- `code-X`: one folder;
- `tree:COMMIT`;
- `run:NAME`;
- `file:PATH[=DEST]`;
- queue lines: `file:...chain10.list.d2`, whose first line must be its own.

It prints the size and md5 and writes `MANIFEST-d2.txt` and a line in `ARCHIVES.txt`. Then:
1. Add `("slm_delta2_2026-11-20.tar.gz", "MD5")` to ARCHIVES in `cell_unpack.py`.
2. The user uploads the delta.
3. Run the cell.

Each tag needs a new name (`build/colab-pack/TAG` must not exist).

## Dry runs (a stub for python, a fake Drive and /content/slmx; CPU only, no torch)

- `dryrun.sh` → `dryrun.log`, on the base:
  - unpack, all 242 files right, nothing unpacked twice;
  - the queue cell, and the wait for a busy process;
  - a cut at step 4,000 of stage one; on the new runtime the list is taken back from Drive and the run carries on from
    step 4,000, then stage two runs and the scores land on Drive;
  - a pair of folders whose slm/model.py differs fails;
  - a text whose md5 is wrong stops the queue.
- `dryrun2.sh` → `dryrun2.log`, base and d1 through `cell_unpack.py`:
  - all 274 files right; a second run unpacks nothing and adds no line twice;
  - `queue.sh` with the four lap jobs, run by the base's chain10.sh: the graphs check passes and laps-tree keeps its
    graphs label;
  - every result folder lands on Drive laps/.
- Fixed before d1 was built: graphs.sh and then.sh wrote into the wrong Drive folder (laps.sh reassigns OUT), and then.sh
  ended with exit 1.
