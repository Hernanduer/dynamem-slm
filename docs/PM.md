# Project records

`tools/pm.sh` keeps an orchestrator's records in a database outside the working tree and commits an encoded copy to the repository: the current plan, tasks, decisions, standing rules, notes, experiments, background processes, and the journal.

To brief an orchestrator, have it run `tools/pm.sh brief`, a one-page command card. After a restart or compaction, `tools/pm.sh resume` prints what it needs to continue.

## What it replaces

Earlier projects kept these records in Markdown. At their size (wgen's `DECISIONS.md` 778 KB, weather's `EXPERIMENTS.md` 519 KB, Transporter's `STATE.md` 359 KB), reading them costs a large share of an agent's context. They also appear in every repository search, need hand-allocated IDs, need commits that race with merges, and need periodic trimming into archive files.

| Previously | Now |
|---|---|
| wgen `LEDGER.md` CURRENT PLAN and its Resume steps; weather's latest `UPDATE` notes; Transporter's resume checklist | The `plan` document, printed by `pm resume` |
| Running, Paused, Ready, Not-yet-planned, and Done tables; wgen's Active table and queue; the queue items in weather's `dash_queue.json` | `task` records with status, `--prio`, `--after`, and `owner`, `where`, `brief`, `next`, `result` fields; `pm next`; `pm ls task --json` for dashboards |
| `DECISIONS.md`, its hand-kept next ID, and "superseded by" edits in headings | `decision` records: automatic IDs, `--supersedes`, `--amends`, append-only |
| Standing user rules; weather's rules and preferences | `rule` records, title short and the verbatim quote in the body |
| `LOG.md`; Transporter's dated journal and "Last updated … Before …" line; weather's `UPDATE` lines | `log` records, and `pm show REF --history` for the changes to any record |
| Follow-ups, tuning backlog, relayed notes for later tasks, watch items, open questions, lessons, gotchas, ideas, handoff notes | `note` records with a tag, and `--about TASK` so they appear on `pm show TASK`. `pm resume` lists the `handoff`, `watch`, and `question` tags until closed |
| `EXPERIMENTS.md` tables | `exp` records with metric fields: `pm ls exp --fields val,T,verdict --sort val` |
| Lists of watcher shell IDs and commands to re-arm | `proc` records; `pm resume` checks each `pid` against its `cmd`, and marks a shell handle `[unverified]` because it cannot be checked from outside |
| wgen's milestone table | `task` records with `--tag milestone` |
| Goal, environment facts, procedures, reference sections | Named `doc` records |
| Archive files | Not needed: closed records leave default views, stay searchable, and print their status on a hit |

Material read from a worktree stays in the repository, because it belongs to the code: architecture documents, task packets and briefs, and review reports. Point a task at them with `-s brief=path`. Configuration read by other programs, such as the dashboard settings in `dash_queue.json`, also stays a file: fields hold strings only.

## Storage

Each project's records exist in two places:

- **The live store** is one SQLite file at `~/.local/share/pm/<name>.db` (`$XDG_DATA_HOME` is honored), named by `.git/pm-store`. Every command reads and writes it.
- **The committed copy** is `.pm-records`, in the project's root in the main checkout. `pm backup` writes it and commits that one file, so the records leave this disk when the repository is pushed.

The live store itself is not tracked. A tracked database would make the main checkout dirty on every record, which `tools/wt.sh` refuses; `git stash` and `git reset --hard` would erase records; each worktree would have its own copy; and two branches' copies could not be merged.

- **Out of reach of other searches.** The live store is outside the tree. In `.pm-records`, each row is ASCII JSON with every byte's top bit flipped, after a leading NUL. No ASCII pattern can match it, and grep, ripgrep, and Git treat it as binary, so `tests/base/test_pm.py` finds nothing with `grep -ra`, `rg -uuu --text`, or `git grep -a`. A non-ASCII search with an explicit text flag can hit by chance and print garbled rows: `grep -ra é` printed 188 KB on the real data. This hides the text from searches; it is not encryption, so anyone with the repository can read the records. Search them with `pm grep`. A file written by `pm export --out` inside a repository is searchable again.
- **Shared by all worktrees.** Every worktree resolves to the same live store, so records need no merging, and removing a worktree loses nothing. `pm backup` from a task worktree still commits on the main checkout, because a task branch carrying the file would conflict on merge. A task's own copy goes stale harmlessly.
- **Safe around merges.** `pm backup` commits only `.pm-records` and leaves other staged work alone. It refuses while `tools/wt.sh merge` is validating, because moving main would abort the merge. If the commit fails, for example on a hook, the checkout is put back as it was.
- **Tied to the repository, not its path.** Moving the repository keeps its records. In a fresh clone, `pm init` rebuilds a store from `.pm-records`. `pm init --attach NAME` uses a store already on this machine instead; that refuses a name with no valid store, and lists the stores that exist.
- **One per project.** `pm init` covers the whole repository. When a repository holds several projects, as `~/engine` holds `wgen` and `worldgen`, run `pm init --subdir` in each. Each project gets its own store and its own `.pm-records`. Their task worktrees find the same stores, and the repository's root then has no store of its own.
- **Created only by `pm init`.** A command from the wrong directory fails instead of starting a second, empty ledger.
- **Safe for parallel agents.** Writes are SQLite transactions. If a write fails, nothing is recorded. Searches release the database before running the regular expression, so a slow search cannot block a writer.
- **Searchable without write access.** It uses a rollback journal rather than WAL, so a read-only sandbox can still run `pm grep`, `pm show`, and `pm resume`. The exception is a store left mid-write by a crash: reads fail with `attempt to write a readonly database` until any command with write access has rolled it back.

**Run `pm backup` at each milestone.** Records written since the last one exist only in the live store, and they leave this disk only when the commit is pushed. `pm resume` reports when the records were last committed, how many have changed since, and whether the commit is pushed; it also says when the branch has no upstream. On the real data in the speed table below, a backup takes about 0.1 seconds and adds about 1 MB of loose Git objects until `git gc` packs them; 40 packed backups took 1.9 MB.

**One clone writes at a time.** Git cannot merge two versions of `.pm-records`. `pm backup` refuses to overwrite a file this store did not write, and `pm resume` flags it. `pm restore` takes those records, and `pm backup --force` replaces them with this store's.

**To undo or repair,** `pm restore` rebuilds the live store from `.pm-records`, even when the store is missing or too damaged to open. `pm restore FILE` takes an older version (`git show HEAD~3:.pm-records > FILE`) or a copy made by `pm backup PATH`. It keeps the previous store beside the live one under `backups/` first, and a bad file changes nothing. `pm import` saves a copy there too before it writes. `pm export --format md|jsonl --out FILE` gives a readable copy.

Codex's `workspace-write` sandbox should block writes to the store and to `.git`. Add the store directory to `sandbox_workspace_write.writable_roots` in user configuration, or approve those commands. This has not been tested under Codex.

## Search

`pm grep` takes grep's common flags and exit codes. Patterns are Python regular expressions, close to ripgrep's syntax: `|` is alternation and `\|` is a literal pipe. POSIX classes such as `[[:digit:]]` and `\<` word boundaries would silently mean something else, so they are refused with a hint. Results are `REF:LINE:text`, newest record first, capped at 200 lines with long lines clipped around the match. The cap notice reports the true totals. `pm show` and the plan in `pm resume` stop at 400 lines or 40,000 characters and say how to continue.

Records are matched in two steps. An FTS5 trigram index holds every record's text, and the literal strings a regular expression requires are looked up there to find candidate records. The regular expression then decides on each candidate's lines. Patterns with no literal of three or more characters, and `-v`, skip the index and scan every record. A test checks that indexed and scanning searches print identical results across a set of patterns and flags.

One difference remains. Under `-i`, Python treats an ASCII `i` as equal to the Turkish `İ` and `ı`, but the index does not, and neither do grep and ripgrep. Text with those letters matches an `-i` search for an ASCII `i` only when the search scans. Python's other case equivalences beyond ASCII are wider than the index's, so non-ASCII literals under `-i` scan instead of using the index.

Python's `re` backtracks, and these records hold lines over 10,000 characters long, so a pattern like `.*merge.*lock.*held.*zz` or `(\w+\s*)+$` can take far longer than its size suggests, where ripgrep's engine stays linear. A search stops after 10 seconds with exit status 2 and a hint; `--timeout` changes that.

Whole-process wall time on 16 threads under a load average of 10 to 14, best of 9 runs, with the 200-line output cap turned off so both tools print every match. The test data is the records of wgen, Transporter, and weather imported together (2.7 MB of text, 1,838 records, 15 MB store), and 20 copies of it (54 MB of text, 36,760 records, 265 MB store). The ripgrep column searches the same text exported to one file.

| Search | pm 2.7 MB | rg 2.7 MB | pm 54 MB | rg 54 MB |
|---|---|---|---|---|
| Rare literal | 24 ms | 3 ms | 49 ms | 11 ms |
| Absent literal | 22 ms | 3 ms | 19 ms | 11 ms |
| Case-insensitive literal | 25 ms | 4 ms | 75 ms | 16 ms |
| Regular expression with a literal | 27 ms | 4 ms | 85 ms | 14 ms |
| Alternation | 31 ms | 3 ms | 173 ms | 16 ms |
| Whole word (`-w`) | 40 ms | 6 ms | 327 ms | 16 ms |
| Common word, 1.4 MB and 29 MB of output | 45 ms | 6 ms | 469 ms | 75 ms |
| No usable literal | 86–143 ms | 6–39 ms | 1.1–2.8 s | 66–826 ms |

About 19 ms of each pm figure is process startup. Ripgrep stays faster throughout, most of all on patterns with no literal, which run in Python's `re`. `tools/pm.sh` avoids version-manager shims and imports a cached module because those two costs alone were about 26 ms per call. Running `python3 tools/pm.py` directly works but is slower.

## Adopting it in an existing project

`pm.py` is a single standard-library file and `pm.sh` finds it beside itself, so a project can call them by absolute path or take a copy. The card names whichever path works from where it is run. Import the old files, check the `left out` line each import prints, then remove the old files from the repository, or searches keep hitting the stale copies.

```bash
pm=~/agents/project-base/tools/pm.sh
$pm init                                    # in ~/engine/wgen: $pm init --subdir
$pm import docs/DECISIONS.md --kind decision --dry-run --split '^## (?P<ref>D[0-9]+)\b.*?— (?P<title>.*)$'
$pm import docs/DECISIONS.md --kind decision --split '^## (?P<ref>D[0-9]+)\b.*?— (?P<title>.*)$'
$pm grep -l -k decision '\(superseded by'   # imported as accepted: review the list, then pm set REF --status superseded
$pm import .orchestration/LOG.md --kind log --split '^- (?P<title>.*)$'
$pm import EXPERIMENTS.md --kind exp --split '^\| (?P<title>[^|]+?) \| (?P<f_change>[^|]*?) \| \**(?P<f_val>[0-9.]+)\**(?: \| \**(?P<f_T>[0-9.]+)\**)?(?: \| \**(?P<f_D>[0-9.]+)\**)?'
$pm add doc state "Project state" --body @docs/STATE.md
$pm backup                                  # commits .pm-records
```

An import is all-or-nothing and keeps the automatic ID sequence ahead of the imported IDs. Named groups set `ref`, `title`, a field for each `f_NAME`, and `date` for an ISO date; records otherwise carry the import time. Text the pattern matches but does not capture after the last group stays in the body, and text outside any heading before the first one is reported as left out. A body line that does not match stays with the record above it, so a table row of another shape is still searchable but gets no fields. The `EXPERIMENTS.md` pattern above fills fields for 166 of weather's 573 table rows, because the rest have other columns or no numeric `val`; refine it per table if you want more. Run IDs such as `day0 / exp_A` are not valid refs, which is why it captures them as the title. Long documents such as a 300 KB `STATE.md` are better split or left behind than stored as one `doc`.

Add the commands and a pointer to this document to the project's agent instructions, as in this repository's [AGENTS.md](../AGENTS.md).
