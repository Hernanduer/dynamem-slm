# For the next Colab runtime

Made on 19 November 2026 (the user: "make sure the remaining performance checks that should've run
on colab are stored for next time I connect colab"). The runtime of that night ended by itself at
about 02:00 local, in the first stage of `exp-mxb-wr`; `exp-mxb-p48` and `exp-mxb-m2` never started.

## What is waiting

Three runs of the two performance reviews (task T002; notes N212, N214), as they were queued, on the
code of that evening (`codec2` = the exact rewrites + qk_norm), each against `colab/exp-mxs-nq-g0`
(95.5 / 95.8; 288,000 and 177,000 tokens a second in the two stages):

| Run | Command in `chain9.list` | What it tests |
|---|---|---|
| `exp-mxb-wr` | `n exp-mxb-wr codec2 codec2-rec1 --qk-norm --write-rank 16` | a write key of its own (Gemini M3) |
| `exp-mxb-m2` | `n exp-mxb-m2 codem2 codem2-rec1 --qk-norm --static-kv` | one set of keys and values a token in the loop (Gemini M2, N228): a speed change |
| `exp-mxb-p48` | `n exp-mxb-p48 codec2 codec2-rec1 --qk-norm --point 48` | the pointer's keys 48 wide (Gemini I2); also run at home on the newer tree (`exp-mxh-p48`) |

About 25 minutes each on Colab. Nothing has to be uploaded: the four code archives are on Drive
(`e2e_out/slm/codec2.tar.gz`, `codec2-rec1.tar.gz`, `codem2.tar.gz`, `codem2-rec1.tar.gz`; fetched and
checked against `runs/diag/code-c2` and `code-m2` on 19 November, md5s in the cell), and so is the mixed text.
The rest (the queue, its list, `colab_w3.sh`, `diag/reach.py`, `diag/unseen.py`, the word list) is
inside the cell.

## Steps

1. The user connects the notebook to a GPU runtime. (The idle runtime of 19 November may still be
   attached: release it first.)
2. Run the state check cell `orzNE9uMJ_Ou`, then the restore cell `62tKksg7KDfZ` (the user approves
   the Drive popup). It rebuilds `/content/slm` and `/content/slmx`.
3. A subagent pastes `runs/colab/next/resume_cell.py` into the scratch cell `rgA_-VHfKbTJ`, runs it
   once, reports the lines it prints (25 at most) and empties the cell. The main session never reads
   or pastes it (rule R019). It checks its own pack and the archives by md5, unpacks what is missing
   and starts `chain9.sh` unless something is already running.
4. Here: `sh runs/diag/colab-watch-all.sh 10` in the background; `tools/pm.sh set exp-mxb-wr --status running`
   (and the other two).
5. Each run as it lands: `python3 runs/diag/by_task.py colab/RUN-g0 colab/exp-mxs-nq-g0`, both test
   sets, the speeds of both stages and the peak memory from its log, a RUNS line in
   `runs/diag/scoreboard.py`, a note, the exp record closed, a row in `docs/RESULTS.md`, commit.
6. When all three are scored, on Drive and pulled: the runtime is released.

`pack/` holds the queue and its list as text. To change the list before the cell is used, edit
`pack/chain9.list` and make the cell again (the script is in the commit that added this file); on a
running queue, `chain9.list` on the runtime is read again before every job.

Not in the queue, and why: a run of the current tree on Colab. The three compare inside the code of
that evening; bringing `--write-rank` and `--static-kv` to the current tree (they exist only in
`code-c2` and `code-m2`) would need a control run of the tree there as well.
