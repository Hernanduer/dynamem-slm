"""pm behavior through its real entry point, in temporary repositories and isolated data directories."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PM = ROOT / "tools" / "pm.sh"
sys.path.insert(0, str(ROOT / "tools"))
import pm as pm_module

SENTINEL = "qzsentinel7741"


class PmCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pm test ")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.data = self.base / "data home"
        self.env = {**os.environ, "XDG_DATA_HOME": str(self.data)}
        self.env.pop("PM_DB", None)
        self.env.pop("PM_ACTOR", None)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "t")
        self.git("config", "user.email", "t@example.invalid")

    def git(self, *args, cwd=None):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                              cwd=cwd or self.repo, check=True, capture_output=True, text=True)

    def run_pm(self, *args, cwd=None, stdin=None, env=None):
        return subprocess.run([str(PM), *args], cwd=cwd or self.repo, env=env or self.env, input=stdin,
                              capture_output=True, text=True, timeout=60)

    def pm(self, *args, **kwargs):
        result = self.run_pm(*args, **kwargs)
        self.assertEqual(result.returncode, 0, f"pm {args}: {result.stderr}")
        return result.stdout

    def fails(self, *args, code=2, **kwargs):
        result = self.run_pm(*args, **kwargs)
        self.assertEqual(result.returncode, code, f"pm {args}: {result.stdout} {result.stderr}")
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr

    def store(self):
        return next(self.data.glob("pm/*.db"))


class StoreLocationTests(PmCase):
    def test_store_is_outside_the_repository_and_invisible_to_repo_searches(self):
        self.pm("init")
        self.pm("add", "decision", f"Decision about {SENTINEL}", "--body", f"Body with {SENTINEL}")
        store = self.store()
        self.assertNotIn(self.repo, store.parents)
        self.assertEqual(self.git("status", "--porcelain").stdout, "")
        self.assertEqual((self.repo / ".git" / "pm-store").read_text(), f".\t{store.stem}\n")
        # The deliberately broad forms an agent might reach for, not just the polite ones.
        searches = [["grep", "-r", "-a", SENTINEL, "."]]
        if shutil.which("rg"):
            searches.append(["rg", "-uuu", "--text", "--no-config", SENTINEL, "."])
        for command in searches:
            found = subprocess.run(command, cwd=self.repo, capture_output=True, text=True)
            self.assertEqual(found.stdout, "", command)
        self.assertIn(SENTINEL, self.pm("grep", SENTINEL))

    def test_every_worktree_and_subdirectory_shares_one_store(self):
        self.pm("init")
        self.git("commit", "-q", "--allow-empty", "-m", "base")
        linked = self.base / "linked tree"
        self.git("worktree", "add", "-q", str(linked), "-b", "task")
        (linked / "deep" / "dir").mkdir(parents=True)
        self.pm("log", "written from a worktree", cwd=linked / "deep" / "dir")
        self.assertIn("written from a worktree", self.pm("grep", "from a worktree"))
        self.assertEqual(len(list(self.data.glob("pm/*.db"))), 1)

    def test_moving_the_repository_keeps_its_records(self):
        self.pm("init")
        self.pm("log", "before the move")
        moved = self.base / "moved"
        self.repo.rename(moved)
        self.assertIn("before the move", self.pm("grep", "before", cwd=moved))

    def test_two_repositories_with_one_name_do_not_mix(self):
        self.pm("init")
        self.pm("log", "first project")
        other = self.base / "elsewhere" / "repo"
        other.mkdir(parents=True)
        self.git("init", "-q", cwd=other)
        self.pm("init", cwd=other)
        self.fails("grep", "first project", code=1, cwd=other)

    def test_no_store_is_created_implicitly(self):
        self.assertIn("pm init", self.fails("log", "lost entry"))
        self.assertFalse(self.data.exists())
        outside = self.base / "not a repo"
        outside.mkdir()
        self.assertIn("Git repository", self.fails("init", cwd=outside))
        self.assertFalse(self.data.exists())

    def test_attach_reconnects_a_fresh_clone(self):
        self.pm("init")
        self.pm("log", "survives a reclone")
        clone = self.base / "clone"
        clone.mkdir()
        self.git("init", "-q", cwd=clone)
        self.assertIn("attached", self.pm("init", "--attach", self.store().stem, cwd=clone))
        self.assertIn("survives", self.pm("grep", "survives", cwd=clone))

    def test_init_twice_keeps_the_store(self):
        self.pm("init")
        self.pm("log", "precious")
        self.assertIn("already initialized", self.pm("init"))
        self.assertIn("precious", self.pm("grep", "precious"))
        self.assertEqual(len(list(self.data.glob("pm/*.db"))), 1)

    def test_attach_refuses_anything_but_an_existing_valid_store(self):
        self.pm("init")
        self.pm("log", "precious")
        keep = self.store().stem
        self.assertIn(keep, self.fails("init", "--attach", "typo-name", "--force"), "the refusal lists real stores")
        self.assertEqual(len(list(self.data.glob("pm/*.db"))), 1)
        (self.data / "pm" / "garbage.db").write_text("not a database at all, just some text\n" * 40)
        self.fails("init", "--attach", "garbage", "--force")
        half = sqlite3.connect(self.data / "pm" / "half.db")
        half.execute("CREATE TABLE items(id)")
        half.commit()
        half.close()
        self.assertIn("half", self.fails("init", "--attach", "half", "--force"))
        for bad in ("../outside", "a/b"):
            self.assertIn("bad store name", self.fails("init", "--attach", bad, "--force"))
        self.assertIn("precious", self.pm("grep", "precious"))

    def test_repointing_needs_force_and_leaves_the_old_store(self):
        self.pm("init")
        self.pm("log", "in the first store")
        first = self.store().stem
        other = self.base / "other"
        other.mkdir()
        self.git("init", "-q", cwd=other)
        self.pm("init", cwd=other)
        second = next(path.stem for path in self.data.glob("pm/*.db") if path.stem != first)
        self.assertIn("--force", self.fails("init", "--attach", second))
        self.assertIn("in the first store", self.pm("grep", "first store"))
        self.pm("init", "--attach", second, "--force")
        self.fails("grep", "first store", code=1)
        self.assertTrue((self.data / "pm" / f"{first}.db").exists())

    def test_subdirectories_can_hold_separate_stores(self):
        """~/engine is one repository holding wgen and worldgen, each with its own decisions from D001."""
        self.git("commit", "-q", "--allow-empty", "-m", "base")
        for name in ("wgen", "worldgen"):
            (self.repo / name / "src").mkdir(parents=True)
            self.pm("init", "--subdir", cwd=self.repo / name)
            self.assertEqual(self.pm("add", "decision", f"First decision of {name}", cwd=self.repo / name).strip(), "D001")
        self.assertEqual(len(list(self.data.glob("pm/*.db"))), 2)
        self.assertIn("of wgen", self.pm("show", "D001", cwd=self.repo / "wgen" / "src"))
        self.assertIn("of worldgen", self.pm("show", "D001", cwd=self.repo / "worldgen"))
        message = self.fails("resume")
        self.assertIn("wgen", message)
        self.assertIn("worldgen", message)
        (self.repo / "wgen" / "tracked").write_text("x")
        self.git("add", "wgen/tracked")
        self.git("commit", "-q", "-m", "make wgen exist in the worktree")
        linked = self.base / "linked"
        self.git("worktree", "add", "-q", str(linked), "-b", "task")
        self.assertIn("of wgen", self.pm("show", "D001", cwd=linked / "wgen"), "a task worktree finds the same store")

    def test_submodule_style_git_file_is_followed(self):
        real = self.base / "modules" / "sub"
        real.mkdir(parents=True)
        sub = self.base / "sub"
        sub.mkdir()
        (sub / ".git").write_text("gitdir: ../modules/sub\n")
        self.pm("init", cwd=sub)
        self.pm("log", "inside a submodule", cwd=sub)
        self.assertTrue((real / "pm-store").exists())

    def test_missing_store_file_is_reported_not_recreated(self):
        self.pm("init")
        store = self.store()
        store.unlink()
        self.assertIn("missing", self.fails("log", "x"))
        self.assertFalse(store.exists())

    def test_interrupted_creation_is_refused_not_half_used(self):
        env = {**self.env, "PM_DB": str(self.base / "interrupted.db")}
        with mock.patch.dict(os.environ, env), mock.patch.object(pm_module, "add_item", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                pm_module.create_store(env["PM_DB"]).close()
        self.assertIn("schema 0", self.fails("log", "x", env=env))

    def test_corrupt_store_error_names_the_file(self):
        self.pm("init")
        store = self.store()
        store.write_text("not a database at all, just some text\n" * 40)
        self.assertIn(str(store), self.fails("where"))

    def test_explicit_db_inside_the_repo_warns(self):
        env = {**self.env, "PM_DB": str(self.repo / "records.db")}
        self.assertIn("inside the repository", self.run_pm("init", env=env).stderr)

    def test_unwritable_git_directory_is_a_clean_error(self):
        if os.geteuid() == 0:
            self.skipTest("root ignores file modes")
        dot_git = self.repo / ".git"
        dot_git.chmod(stat.S_IRUSR | stat.S_IXUSR)
        self.addCleanup(dot_git.chmod, stat.S_IRWXU)
        self.assertIn("cannot write", self.fails("init"))
        self.assertFalse(self.data.exists())

    def test_read_only_store_can_still_be_searched(self):
        if os.geteuid() == 0:
            self.skipTest("root ignores file modes")
        self.pm("init")
        self.pm("log", "readable entry")
        store = self.store()
        store.chmod(stat.S_IRUSR)
        store.parent.chmod(stat.S_IRUSR | stat.S_IXUSR)
        self.addCleanup(store.parent.chmod, stat.S_IRWXU)
        self.assertIn("readable entry", self.pm("grep", "readable"))
        self.assertIn("readable entry", self.pm("resume"))

    def test_runs_by_absolute_path_and_through_a_symlink(self):
        self.pm("init")
        link = self.base / "pm-link"
        link.symlink_to(PM)
        result = subprocess.run([str(link), "where"], cwd=self.repo, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class RecordTests(PmCase):
    def setUp(self):
        super().setUp()
        self.pm("init")

    def test_ids_are_sequential_and_stay_ahead_of_explicit_ones(self):
        self.assertEqual(self.pm("add", "decision", "one").strip(), "D001")
        self.assertEqual(self.pm("add", "decision", "D050", "explicit").strip(), "D050")
        self.assertEqual(self.pm("add", "decision", "after explicit").strip(), "D051")
        self.assertEqual(self.pm("add", "note", "a note").strip(), "N001")
        self.assertEqual(self.pm("add", "task", "named-1", "a named task").strip(), "named-1")
        self.assertIn("quote", self.fails("add", "note", "fix", "typo"), "an unquoted title must not become a ref")
        self.fails("add", "task", "NAMED-1", "refs are case-insensitive")
        self.fails("add", "task", "has space", "bad ref")

    def test_parallel_writers_all_succeed_with_unique_ids(self):
        script = 'for i in 1 2 3 4 5; do "$0" add note "from $1 number $i" || exit 1; done'
        workers = [subprocess.Popen(["sh", "-c", script, str(PM), str(n)], cwd=self.repo, env=self.env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for n in range(8)]
        refs = []
        for worker in workers:
            out, err = worker.communicate(timeout=120)
            self.assertEqual(worker.returncode, 0, err)
            refs += out.split()
        self.assertEqual(len(refs), 40)
        self.assertEqual(len(set(refs)), 40)
        self.assertEqual(len(self.pm("grep", "-c", "from . number").splitlines()), 40)

    def test_superseding_marks_the_old_decision_and_shows_in_search(self):
        self.pm("add", "decision", "Pits may be shallow")
        self.pm("add", "decision", "Pits are never breached", "--supersedes", "d001", "--by", "user")
        old = self.pm("show", "D001")
        self.assertIn("[superseded]", old)
        self.assertIn("superseded by: D002", old)
        self.assertIn("supersedes: D001", self.pm("show", "D002"))
        hits = self.pm("grep", "Pits")
        self.assertIn("D001[superseded]:title:Pits may", hits)
        self.assertIn("D002:title:Pits are", hits)
        self.assertNotIn("D001", self.pm("grep", "Pits may|Pits are", "--live"))

    def test_amending_links_without_closing(self):
        self.pm("add", "decision", "Original")
        self.pm("add", "decision", "Refinement", "--amends", "D001")
        shown = self.pm("show", "D001")
        self.assertIn("[accepted]", shown)
        self.assertIn("amended by: D002", shown)

    def test_failed_write_leaves_nothing_behind(self):
        self.fails("add", "decision", "Replaces nothing", "--supersedes", "D404")
        self.pm("add", "note", "not a decision")
        self.fails("add", "decision", "Wrong target", "--supersedes", "N001")
        self.fails("grep", "Replaces nothing|Wrong target", code=1)
        self.assertEqual(self.pm("show", "N001").count("[open]"), 1)
        self.assertEqual(self.pm("add", "decision", "first real").strip(), "D001")

    def test_decisions_and_log_are_append_only_unless_forced(self):
        self.pm("add", "decision", "Settled", "--body", "original text")
        self.pm("log", "something happened")
        self.assertIn("append-only", self.fails("set", "D001", "--body", "rewritten"))
        self.assertIn("append-only", self.fails("set", "D001", "--title", "rewritten"))
        self.assertIn("append-only", self.fails("set", "L001", "--append", "rewritten"))
        self.pm("set", "D001", "--status", "rejected")
        self.pm("set", "D001", "--body", "fixed typo", "--force")
        self.assertIn("fixed typo", self.pm("show", "D001"))
        self.assertIn("original text", self.pm("show", "D001", "--rev", "1"))

    def test_waiting_on_stdin_does_not_block_other_writers(self):
        waiting = subprocess.Popen([str(PM), "set", "plan", "--body", "-"], cwd=self.repo, env=self.env, text=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        self.addCleanup(waiting.wait)
        self.addCleanup(waiting.stdin.close)
        time.sleep(0.3)
        result = subprocess.run([str(PM), "log", "written meanwhile"], cwd=self.repo, env=self.env, capture_output=True,
                                text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_status_and_kind_typos_are_refused(self):
        self.assertIn("status must be one of", self.fails("add", "task", "x", "--status", "doen"))
        self.pm("add", "task", "x")
        self.assertIn("status must be one of", self.fails("set", "T001", "--status", "doen"))
        self.assertIn("unknown kind", self.fails("add", "tusk", "x"))
        self.assertIn("no record", self.fails("set", "NOPE", "--status", "done"))
        self.assertIn("nothing to change", self.fails("set", "T001"))

    def test_only_a_decision_can_supersede_and_never_itself(self):
        self.pm("add", "decision", "Standing")
        self.assertIn("only a decision", self.fails("add", "note", "x", "--supersedes", "D001"))
        self.assertIn("[accepted]", self.pm("show", "D001"))
        self.assertIn("itself", self.fails("set", "D001", "--supersedes", "D001"))
        self.pm("add", "decision", "Later")
        self.pm("set", "D002", "--supersedes", "D001")
        self.assertIn("[superseded]", self.pm("show", "D001"), "set --supersedes must close its target")

    def test_refused_write_leaves_no_journal_for_read_only_searches(self):
        self.pm("add", "note", "not a decision")
        self.fails("add", "decision", "Wrong target", "--supersedes", "N001")
        self.assertEqual(list(self.data.glob("pm/*-journal")), [])

    def test_no_op_change_adds_no_revision(self):
        self.pm("add", "task", "NOOP", "x", "--status", "ready", "--after", "OTHER")
        self.pm("set", "NOOP", "--status", "ready", "--after", "OTHER")
        self.assertIn("has not changed", self.pm("show", "NOOP", "--history"))

    def test_empty_stdin_or_file_is_refused_instead_of_wiping(self):
        self.pm("set", "plan", "--body", "precious plan")
        self.assertIn("empty", self.fails("set", "plan", "--body", "-", stdin=""))
        empty = self.base / "empty.md"
        empty.write_text("")
        self.assertIn("empty", self.fails("set", "plan", "--body", f"@{empty}"))
        self.assertIn("precious plan", self.pm("show", "plan"))
        self.pm("set", "plan", "--body", "")
        self.assertNotIn("precious plan", self.pm("show", "plan"), "an explicit empty string does clear it")

    def test_nul_bytes_do_not_hide_later_text_from_search(self):
        self.pm("add", "note", "n", "--body", "-", stdin="before\0after stdinneedle\n")
        path = self.base / "binary.log"
        path.write_bytes(b"head\0tail fileneedle\n")
        self.pm("add", "note", "f", "--body", f"@{path}")
        source = self.base / "import.md"
        source.write_bytes(b"## one\nfirst\0second importneedle\n")
        self.pm("import", str(source), "--kind", "note", "--split", "^## (?P<title>.*)$")
        for word in ("stdinneedle", "fileneedle", "importneedle"):
            self.assertIn(word, self.pm("grep", word))

    def test_crlf_and_multiline_fields_are_normalized_for_search(self):
        self.pm("add", "note", "crlf", "--body", "-", stdin="one\r\ntwo\r\n")
        self.assertEqual(self.pm("grep", "one$").splitlines(), ["N001:1:one"])
        self.pm("add", "task", "MF", "x", "-s", "next=first line\nsecond line")
        self.assertEqual(self.pm("grep", "first line second").strip(), "MF[planned]:next:first line second line")

    def test_show_is_bounded_and_can_continue(self):
        self.pm("add", "doc", "long", "many lines", "--body", "-", stdin="\n".join(f"row {n}" for n in range(1, 1001)))
        capped = self.run_pm("show", "long")
        self.assertIn("row 400\n", capped.stdout)
        self.assertNotIn("row 401\n", capped.stdout)
        self.assertIn("--lines 401-", capped.stderr)
        self.assertIn("row 1000", self.pm("show", "long", "--full"))
        self.pm("add", "doc", "wide", "very long lines", "--body", "-", stdin="\n".join("y" * 30000 for _ in range(5)))
        wide = self.run_pm("show", "wide")
        self.assertLess(len(wide.stdout), 41000)
        self.assertIn("--lines 2-", wide.stderr)
        self.pm("add", "doc", "giant", "one enormous line", "--body", "-", stdin="z" * 300000)
        giant = self.run_pm("show", "giant")
        self.assertLess(len(giant.stdout), 41000)
        self.assertIn("--full", giant.stderr)

    def test_show_line_ranges_are_exact_and_checked(self):
        self.pm("add", "note", "n", "--body", "first\nsecond\nthird\nfourth")
        self.assertEqual(self.pm("show", "N001", "--lines", "2-3").splitlines(), ["2:second", "3:third"])
        self.assertEqual(self.pm("show", "N001", "--lines", "4").splitlines(), ["4:fourth"])
        self.assertEqual(self.pm("show", "N001", "--lines", "3-").splitlines(), ["3:third", "4:fourth"])
        self.assertIn("2:second", self.pm("show", "N001", "-n"))
        for bad in ("0-2", "99", "3-2"):
            self.assertIn("4 body lines", self.fails("show", "N001", "--lines", bad))

    def test_every_change_keeps_a_revision_with_the_old_text(self):
        self.pm("set", "plan", "--body", "version one")
        self.pm("set", "plan", "--body", "version two", "--by", "main")
        self.pm("set", "plan", "--tag", "m6")
        self.assertEqual(self.pm("show", "plan").count("version two"), 1)
        history = self.pm("show", "plan", "--history").splitlines()
        self.assertEqual(len(history), 3)
        self.assertIn("changed body", history[1])
        self.assertIn("by main", history[1])
        self.assertIn("changed tags", history[2])
        self.assertIn("version one", self.pm("show", "plan", "--rev", "2"))
        self.fails("show", "plan", "--rev", "9")

    def test_body_sources(self):
        self.pm("add", "note", "from stdin", "--body", "-", stdin="line one\nline two\n")
        path = self.base / "body.md"
        path.write_text("from a file\n")
        self.pm("add", "note", "from file", "--body", f"@{path}")
        self.assertIn("line two", self.pm("show", "N001"))
        self.assertIn("from a file", self.pm("show", "N002"))
        self.fails("add", "note", "x", "--body", "@/no/such/file")
        self.pm("set", "N001", "--append", "later addition")
        self.assertRegex(self.pm("show", "N001"), r"\[\d{4}-\d\d-\d\dT[\d:]+Z\] later addition")

    def test_title_with_equals_and_leading_dash_text(self):
        self.pm("add", "note", "K_eff=0.7 is what we use")
        self.assertIn("K_eff=0.7", self.pm("show", "N001"))
        self.pm("log", "- dash leading entry")
        self.assertIn("dash leading", self.pm("grep", "dash leading"))

    def test_fields_tags_and_links_are_searchable_and_removable(self):
        self.pm("add", "task", "A-1", "title", "-s", "owner=agent77", "-s", "next=merge it", "--tag", "m6", "--after", "B-2")
        self.assertIn("A-1[planned]:owner:agent77", self.pm("grep", "agent77"))
        self.assertIn("A-1[planned]:next:merge it", self.pm("grep", "^merge"))
        self.assertIn("A-1[planned]:after:B-2", self.pm("grep", "B-2"))
        self.assertIn("A-1[planned]:tags:m6", self.pm("grep", "-w", "m6"))
        self.pm("set", "A-1", "-s", "owner=", "--untag", "m6", "--unlink", "after:B-2")
        for gone in ("agent77", "-w m6", "B-2"):
            self.fails("grep", *gone.split(), code=1)


class TaskTests(PmCase):
    def setUp(self):
        super().setUp()
        self.pm("init")

    def test_next_orders_by_priority_and_releases_when_dependencies_finish(self):
        self.pm("add", "task", "LATE", "low priority", "--status", "ready", "--prio", "9")
        self.pm("add", "task", "SOON", "high priority", "--status", "ready", "--prio", "1")
        self.pm("add", "task", "AFTER", "waits", "--status", "ready", "--prio", "0", "--after", "SOON")
        self.pm("add", "task", "ORPHAN", "future dep", "--status", "planned", "--after", "NOT-YET")
        self.pm("add", "task", "BUSY", "excluded", "--status", "running")
        lines = self.pm("next").splitlines()
        self.assertTrue(lines[0].startswith("SOON"))
        self.assertTrue(lines[1].startswith("LATE"))
        self.assertIn("waits: AFTER on SOON (ready)", lines[2])
        self.assertIn("waits: ORPHAN on NOT-YET (no such record)", lines[3])
        self.assertNotIn("BUSY", "".join(lines))
        self.pm("set", "SOON", "--status", "done")
        self.assertTrue(self.pm("next").startswith("AFTER"))

    def test_closed_tasks_leave_the_default_list_but_stay_on_record(self):
        self.pm("add", "task", "OLD", "finished", "--status", "done", "-s", "result=abc123")
        self.pm("add", "task", "NEW", "live")
        listed = self.pm("ls", "task")
        self.assertIn("NEW", listed)
        self.assertNotIn("OLD", listed)
        self.assertIn("OLD", self.pm("ls", "task", "--all"))
        self.assertIn("abc123", self.pm("grep", "abc123"))

    def test_show_gathers_what_concerns_a_task(self):
        self.pm("add", "task", "T-1", "the task", "--status", "paused")
        self.pm("add", "note", "relayed for later", "--about", "T-1", "--tag", "relay")
        self.pm("add", "note", "paused at step 4", "--tag", "handoff", "--about", "T-1", "--body", "exact next steps")
        self.pm("log", "it paused", "--about", "T-1")
        shown = self.pm("show", "T-1")
        for text in ("relayed for later", "paused at step 4", "it paused"):
            self.assertIn(text, shown)
        self.assertIn("relayed", self.pm("ls", "note", "--about", "T-1"))

    def test_shows_more_hint_leads_to_the_rest(self):
        self.pm("add", "task", "BUSY", "a talkative task")
        for number in range(25):
            self.pm("log", f"entry {number}", "--about", "BUSY")
        self.assertIn("5 more", self.pm("show", "BUSY"))
        self.assertEqual(len(self.pm("ls", "--all", "--about", "BUSY").splitlines()), 25)

    def test_note_for_a_task_that_does_not_exist_yet_reaches_it_once_created(self):
        self.pm("add", "note", "advice for the future", "--about", "M9")
        self.pm("add", "task", "M9", "created later")
        self.assertIn("advice for the future", self.pm("show", "M9"))

    def test_experiment_catalog_sorts_numerically(self):
        self.pm("add", "exp", "ten", "x", "-s", "val=10.5", "-s", "verdict=worse")
        self.pm("add", "exp", "nine", "y", "-s", "val=9.5", "-s", "verdict=best")
        self.pm("add", "exp", "none", "z", "--status", "running")
        rows = self.pm("ls", "exp", "--fields", "val,verdict", "--sort", "val").splitlines()
        self.assertEqual([row.split()[0] for row in rows], ["nine", "ten", "none"])
        self.assertIn("val=9.5 verdict=best", rows[0])
        rows = json.loads(self.pm("ls", "exp", "--sort", "val", "--desc", "--json"))
        self.assertEqual([row["ref"] for row in rows], ["ten", "nine", "none"], "missing values stay last")

    def test_sort_keeps_numbers_first_and_blanks_last_in_both_directions(self):
        for ref, value in (("one", "1"), ("nine", "9"), ("diverged", "nan"), ("text", "pending"), ("half", "0.5")):
            self.pm("add", "exp", ref, "x", "-s", f"val={value}")
        self.pm("add", "exp", "blank", "x")
        def order(*flags):
            return [row["ref"] for row in json.loads(self.pm("ls", "exp", "--sort", "val", "--json", *flags))]
        self.assertEqual(order()[:3], ["half", "one", "nine"])
        self.assertEqual(order()[-1], "blank")
        self.assertEqual(order("--desc")[:3], ["nine", "one", "half"])
        self.assertEqual(order("--desc")[-1], "blank")
        self.assertEqual(order("--desc", "--limit", "1"), ["nine"])

    def test_json_listing_is_complete_unless_limited(self):
        for number in range(60):
            self.pm("add", "task", f"bulk{number}", "x")
        self.assertEqual(len(json.loads(self.pm("ls", "task", "--json"))), 60)
        self.assertEqual(len(json.loads(self.pm("ls", "task", "--json", "--limit", "5"))), 5)
        text = self.run_pm("ls", "task")
        self.assertEqual(len(text.stdout.splitlines()), 50)
        self.assertIn("50 of 60", text.stderr)

    def test_status_typos_in_filters_are_refused(self):
        self.pm("add", "task", "x", "--status", "running")
        self.assertIn("unknown status", self.fails("ls", "task", "--status", "runing"))
        self.assertIn("unknown status", self.fails("grep", "x", "--status", "runing"))
        self.assertIn("x", self.pm("ls", "task", "--status", "running,paused"))


class ResumeTests(PmCase):
    def test_resume_carries_what_a_fresh_session_needs(self):
        self.pm("init")
        self.pm("set", "plan", "--body", "PHASE M6. Resume: read D3xx.")
        self.pm("add", "rule", "Never pause to ask", "--by", "user")
        self.pm("add", "rule", "An old rule", "--status", "retired")
        self.pm("add", "task", "RUN", "running one", "--status", "running", "-s", "owner=a19", "-s", "where=wt/run")
        self.pm("add", "task", "PAUSED", "paused one", "--status", "paused")
        self.pm("add", "task", "READY", "ready one", "--status", "ready")
        self.pm("add", "task", "GONE", "finished one", "--status", "done")
        self.pm("add", "exp", "run7", "experiment in flight", "--status", "running")
        self.pm("add", "proc", "dead", "dead watcher", "-s", "pid=4000000", "-s", "cmd=watch it")
        self.pm("add", "proc", "live", "live watcher", "-s", f"pid={os.getpid()}")
        self.pm("add", "proc", "shell", "shell watcher", "-s", "handle=b5bg")
        self.pm("add", "proc", "off", "stopped watcher", "--status", "stopped")
        self.pm("add", "note", "handoff to read", "--tag", "handoff", "--about", "PAUSED")
        self.pm("add", "note", "closed handoff", "--tag", "handoff", "--status", "closed")
        self.pm("add", "note", "watch this", "--tag", "watch")
        self.pm("add", "note", "ask this", "--tag", "question")
        self.pm("add", "note", "closed watch", "--tag", "watch", "--status", "closed")
        self.pm("add", "note", "some followup", "--tag", "followup")
        self.pm("add", "doc", "environment", "machine facts", "--body", "x" * 3000)
        for number in range(20):
            self.pm("log", f"journal entry {number}")
        text = self.pm("resume")
        for wanted in ("PHASE M6", "Never pause to ask", "RUN [running] running one owner=a19 where=wt/run",
                       "PAUSED [paused]", "READY [ready]", "experiment in flight", "[DEAD pid 4000000]",
                       f"[alive pid {os.getpid()}]", "[unverified] handle=b5bg", "handoff to read", "watch this", "ask this",
                       "followup=1", "environment(3k)", "journal entry 19", "not committed yet"):
            self.assertIn(wanted, text)
        for absent in ("An old rule", "finished one", "stopped watcher", "closed watch", "closed handoff", "some followup",
                       "journal entry 7\n", "xxxx"):
            self.assertNotIn(absent, text)
        self.assertLess(text.index("journal entry 18"), text.index("journal entry 19"))

    def test_ages_count_from_utc(self):
        stamp = pm_module.now()
        self.assertEqual(pm_module.age(stamp), "just now")
        with mock.patch.dict(os.environ, {"TZ": "America/Chicago"}):
            time.tzset()
            self.addCleanup(time.tzset)
            self.assertEqual(pm_module.age(stamp), "just now")
            old = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 7200))
            self.assertEqual(pm_module.age(old), "2h ago")

    def test_process_checks_catch_reused_and_foreign_pids(self):
        self.pm("init")
        sleeper = subprocess.Popen(["sleep", "30"])
        self.addCleanup(sleeper.wait)
        self.addCleanup(sleeper.kill)
        self.pm("add", "proc", "right", "right program", "-s", f"pid={sleeper.pid}", "-s", "cmd=sleep 30")
        self.pm("add", "proc", "reused", "pid reused", "-s", f"pid={sleeper.pid}", "-s", "cmd=python3 tools/ctx_watch.py 450")
        self.pm("add", "proc", "foreign", "not ours", "-s", "pid=1")
        self.pm("add", "proc", "huge", "absurd pid", "-s", "pid=99999999999999999999")
        text = self.pm("resume")
        self.assertRegex(text, rf"right program \[alive pid {sleeper.pid}\]")
        self.assertRegex(text, rf"pid reused \[pid {sleeper.pid} runs something else\]")
        if os.geteuid() != 0:
            self.assertIn("not ours [pid 1 belongs to another user]", text)
        self.assertIn("absurd pid [DEAD", text)

    def test_resume_caps_the_queue(self):
        self.pm("init")
        for number in range(13):
            self.pm("add", "task", f"q{number}", f"queued {number}", "--status", "ready", "--prio", str(number))
        text = self.pm("resume", "--queue", "4")
        self.assertIn("queued 3", text)
        self.assertNotIn("queued 4", text)
        self.assertIn("9 more", text)

    def test_oversized_plan_is_bounded_with_a_way_to_continue(self):
        self.pm("init")
        self.pm("set", "plan", "--body", "-", stdin="\n".join(f"plan line {n}" for n in range(3000)))
        result = self.run_pm("resume")
        self.assertIn("plan line 399\n", result.stdout)
        self.assertNotIn("plan line 400\n", result.stdout)
        self.assertIn("pm show plan --lines 401-", result.stderr)

    def test_resume_on_a_new_store_points_at_the_next_step(self):
        self.pm("init")
        self.assertIn("pm set plan", self.pm("resume"))


class GrepFlagTests(PmCase):
    def setUp(self):
        super().setUp()
        self.pm("init")
        body = "\n".join(["alpha one", "Beta two", "gamma three", "delta four", "epsilon five", "alphabet soup"])
        self.pm("add", "doc", "greek", "Greek letters", "--body", body)
        self.pm("add", "note", "alpha title note", "--tag", "misc")

    def test_exit_codes_match_grep(self):
        self.assertEqual(self.run_pm("grep", "alpha").returncode, 0)
        self.assertEqual(self.run_pm("grep", "nothing here").returncode, 1)
        self.assertEqual(self.run_pm("grep", "(").returncode, 2)
        self.assertEqual(self.run_pm("grep").returncode, 2)

    def test_output_is_ref_line_text_newest_first(self):
        self.assertEqual(self.pm("grep", "alpha").splitlines(), [
            "N001:title:alpha title note", "greek:1:alpha one", "greek:6:alphabet soup"])

    def test_case_word_line_and_fixed_flags(self):
        self.assertEqual(self.pm("grep", "-i", "BETA").splitlines(), ["greek:2:Beta two"])
        self.fails("grep", "BETA", code=1)
        self.assertEqual(self.pm("grep", "-w", "alpha").splitlines(), ["N001:title:alpha title note", "greek:1:alpha one"])
        self.assertEqual(self.pm("grep", "-x", "alpha one").splitlines(), ["greek:1:alpha one"])
        self.fails("grep", "-x", "alpha", code=1)
        self.pm("add", "note", "literal a.b*c here")
        self.assertIn("a.b*c", self.pm("grep", "-F", "a.b*c"))
        self.fails("grep", "-F", "a.b.c", code=1)

    def test_word_match_at_non_word_edges(self):
        self.pm("add", "note", "uses C++ today and calls foo() per D018: rule")
        self.assertIn("C++", self.pm("grep", "-wF", "C++"))
        self.assertIn("foo()", self.pm("grep", "-wF", "foo()"))
        self.assertIn("D018:", self.pm("grep", "-w", "D018:"))
        self.fails("grep", "-w", "D01", code=1)
        self.fails("grep", "-w", "use", code=1)
        # The same answers as grep itself, whose rule is only that the neighbors are non-word characters.
        for flags, pattern in ((["-wF"], "C+"), (["-wF"], "C++"), (["-wF"], "foo"), (["-w"], "use"), (["-w"], "D01"), (["-w"], "D018")):
            real = subprocess.run(["grep", *flags, pattern], input="uses C++ today and calls foo() per D018: rule\n", capture_output=True, text=True)
            self.assertEqual(self.run_pm("grep", *flags, pattern, "-k", "note").returncode, real.returncode, (flags, pattern))

    def test_other_regex_dialects_are_refused_rather_than_misread(self):
        self.pm("add", "note", "year 2026 and the foo word")
        self.assertIn("POSIX", self.fails("grep", "[[:digit:]]{4}"))
        self.assertIn(r"\b", self.fails("grep", r"\<foo\>"))
        result = self.run_pm("grep", "-F", r"nothing\|here")
        self.assertEqual(result.stderr, "", "under -F the pipe hint is wrong")
        self.fails("grep", "-F", "[[:digit:]]", code=1)

    def test_only_matching_skips_empty_matches_context_and_respects_the_cap(self):
        self.assertEqual(self.pm("grep", "-o", "z*", "-k", "doc"), "", "empty matches print nothing")
        self.assertEqual(self.pm("grep", "-o", "-C1", "gamma").splitlines(), ["greek:3:gamma"], "grep prints no context with -o")
        self.pm("add", "doc", "many", "many", "--body", "\n".join(["hit hit hit"] * 50))
        capped = self.run_pm("grep", "-o", "hit", "--max-lines", "10")
        self.assertEqual(len(capped.stdout.splitlines()), 10)
        self.assertIn("capped", capped.stderr)

    def test_max_count_includes_a_title_hit(self):
        self.pm("add", "note", "needle in the title", "--body", "needle in the body\nneedle again")
        self.assertEqual(self.pm("grep", "-m1", "needle").splitlines(), ["N002:title:needle in the title"])
        self.assertEqual(self.pm("grep", "-m2", "needle").splitlines(), ["N002:title:needle in the title", "N002:1:needle in the body"])

    def test_unusual_input_never_tracebacks(self):
        with_bad_byte = subprocess.run([str(PM).encode(), b"log", b"bad \xff byte"], cwd=self.repo, env=self.env, capture_output=True)
        self.assertEqual(with_bad_byte.returncode, 0, with_bad_byte.stderr)
        self.assertIn("bad", self.pm("grep", "bad .* byte"))
        deep = "(" * 3000 + "x" + ")" * 3000
        self.assertNotIn("Traceback", self.fails("grep", deep))
        self.assertNotIn("Traceback", self.fails("add", "task", "x", "--prio", "99999999999999999999"))
        self.assertNotIn("Traceback", self.fails("add", "decision", "D99999999999999999999", "x"))

    def test_since_accepts_a_space_and_until_is_exclusive(self):
        soon = time.strftime("%Y-%m-%d %H:%M", time.gmtime(time.time() + 60))
        self.fails("grep", "alpha", "--since", soon, code=1)
        self.assertIn("alpha", self.pm("grep", "alpha", "--until", soon))
        self.assertIn("alpha", self.pm("grep", "alpha", "--since", "2000-01-01 23:59"))

    def test_combined_short_flags_and_no_op_muscle_memory(self):
        self.assertEqual(self.pm("grep", "-in", "BETA").splitlines()[0], "greek:2:Beta two")
        self.assertIn("greek:1:alpha one", self.pm("grep", "-rnHE", "alpha"))

    def test_multiple_patterns_and_alternation(self):
        expected = ["greek:2:Beta two", "greek:3:gamma three"]
        self.assertEqual(self.pm("grep", "-e", "Beta", "-e", "gamma").splitlines(), expected)
        self.assertEqual(self.pm("grep", "Beta|gamma").splitlines(), expected)
        self.assertEqual(self.pm("grep", "-F", "-e", "Beta", "-e", "gamma").splitlines(), expected)

    def test_bre_alternation_gets_a_hint(self):
        self.assertIn("alternation", self.fails("grep", r"Beta\|gamma", code=1))

    def test_invert_only_matching_count_and_list(self):
        inverted = self.pm("grep", "-v", "a", "-k", "doc").splitlines()
        self.assertIn("greek:5:epsilon five", inverted)
        self.assertIn("greek:title:Greek letters", inverted)
        self.assertNotIn("greek:1:alpha one", inverted)
        self.assertEqual(self.pm("grep", "-o", "alph[a-z]+", "-k", "doc").splitlines(), ["greek:1:alpha", "greek:6:alphabet"])
        self.assertEqual(self.pm("grep", "-c", "alpha").splitlines(), ["N001:1", "greek:2"])
        self.assertEqual(self.pm("grep", "-l", "alpha").splitlines(), ["N001", "greek"])

    def test_context_uses_grep_separators(self):
        self.pm("add", "doc", "lines", "numbered", "--body", "\n".join(f"line{n}" for n in range(1, 21)))
        out = self.pm("grep", "-C1", "line(5|15)$", "-k", "doc").splitlines()
        self.assertEqual(out, ["lines-4-line4", "lines:5:line5", "lines-6-line6", "--",
                               "lines-14-line14", "lines:15:line15", "lines-16-line16"])
        self.assertEqual(self.pm("grep", "-A1", "line20$").splitlines(), ["lines:20:line20"])
        self.assertEqual(self.pm("grep", "-B1", "line1$").splitlines(), ["lines:1:line1"])
        out = self.pm("grep", "-A1", "alpha one|line1$", "-k", "doc").splitlines()
        self.assertEqual(out, ["lines:1:line1", "lines-2-line2", "--", "greek:1:alpha one", "greek-2-Beta two"])

    def test_max_count_is_per_record(self):
        self.assertEqual(self.pm("grep", "-m1", "alpha").splitlines(), ["N001:title:alpha title note", "greek:1:alpha one"])

    def test_scope_filters(self):
        self.pm("add", "decision", "alpha decision", "--tag", "m6", "--by", "user")
        self.pm("add", "decision", "alpha closed", "--status", "rejected")
        self.pm("add", "note", "alpha about", "--about", "D001")
        self.assertEqual(self.pm("grep", "alpha", "-k", "decision", "--live").splitlines(), ["D001:title:alpha decision"])
        self.assertEqual(self.pm("grep", "alpha", "--tag", "m6").splitlines(), ["D001:title:alpha decision"])
        self.assertEqual(self.pm("grep", "alpha", "--by", "USER").splitlines(), ["D001:title:alpha decision"])
        self.assertEqual(self.pm("grep", "alpha", "--about", "D001").splitlines(), ["N002:title:alpha about"])
        self.assertIn("D002[rejected]", self.pm("grep", "alpha", "--status", "rejected"))
        self.assertIn("alpha", self.pm("grep", "alpha", "--since", "1d"))
        self.fails("grep", "alpha", "--until", "2000-01-01", code=1)
        self.assertIn("expected", self.fails("grep", "alpha", "--since", "yesterday"))

    def test_log_hits_carry_their_timestamp(self):
        self.pm("log", "merged b2b0c0c9")
        self.assertRegex(self.pm("grep", "b2b0c0c9"), r"^L001\[\d{4}-\d\d-\d\dT\d\d:\d\dZ\]:title:merged")

    def test_long_lines_are_clipped_around_the_match(self):
        line = "x" * 3000 + " needle " + "y" * 3000
        self.pm("add", "note", "long", "--body", line)
        hit = self.pm("grep", "needle").strip()
        self.assertIn("needle", hit)
        self.assertLess(len(hit), 450)
        self.assertIn("…", hit)
        self.assertGreater(len(self.pm("grep", "needle", "--width", "0")), 6000)

    def test_output_cap_reports_the_true_total(self):
        self.pm("add", "doc", "many", "many lines", "--body", "\n".join(f"hit {n}" for n in range(500)))
        result = self.run_pm("grep", "^hit")
        self.assertEqual(len(result.stdout.splitlines()), 200)
        self.assertIn("500 matching lines in 1 records", result.stderr)
        self.assertEqual(len(self.pm("grep", "^hit", "--max-lines", "0").splitlines()), 500)
        self.assertEqual(self.run_pm("grep", "alpha").stderr, "")
        exact = self.run_pm("grep", "^hit [0-9]$", "--max-lines", "10")
        self.assertEqual(len(exact.stdout.splitlines()), 10)
        self.assertEqual(exact.stderr, "", "no notice when nothing was cut")

    def test_slow_pattern_is_stopped_and_does_not_block_writers(self):
        self.pm("add", "note", "backtracker", "--body", "-", stdin="word " * 400 + "!\n")
        slow = subprocess.Popen([str(PM), "grep", r"(\w+\s*)+$", "--no-index", "--timeout", "3"], cwd=self.repo, env=self.env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(slow.wait)
        self.addCleanup(slow.kill)
        time.sleep(0.5)
        self.assertIsNone(slow.poll(), "the pattern must still be running for this test to mean anything")
        started = time.monotonic()
        self.pm("log", "written during the slow search")
        self.assertLess(time.monotonic() - started, 2)
        _, errors = slow.communicate(timeout=30)
        self.assertEqual(slow.returncode, 2)
        self.assertIn("stopped after 3 s", errors)
        self.assertNotIn("Traceback", errors)

    def test_reader_with_a_stalled_pipe_does_not_block_writers(self):
        # Several records: Python pre-fetches a row, so a single one would release the lock anyway.
        for name in ("many1", "many2", "many3"):
            self.pm("add", "doc", name, "many lines", "--body", "-", stdin="\n".join(f"hit {n}" for n in range(60000)))
        stalled = subprocess.Popen([str(PM), "grep", "^hit", "--max-lines", "0"], cwd=self.repo, env=self.env,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.addCleanup(stalled.wait)
        self.addCleanup(stalled.stdout.close)
        self.addCleanup(stalled.kill)
        time.sleep(0.5)
        started = time.monotonic()
        self.pm("log", "written past a stalled reader")
        self.assertLess(time.monotonic() - started, 2)

    def test_closed_pipe_is_not_an_error(self):
        self.pm("add", "doc", "many", "many lines", "--body", "-", stdin="\n".join(f"hit {n}" for n in range(20000)))
        result = subprocess.run(f"'{PM}' grep --max-lines 0 --width 0 '^hit' | head -1", shell=True, cwd=self.repo,
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.stdout.count("\n"), 1)
        self.assertNotIn("Traceback", result.stderr)

    def test_non_ascii_survives_a_c_locale(self):
        self.pm("add", "note", "≈ 15 s → per test °F")
        env = {**self.env, "LC_ALL": "C", "LANG": "C"}
        out = subprocess.run([str(PM), "grep", "per test"], cwd=self.repo, env=env, capture_output=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("≈ 15 s → per test °F", out.stdout.decode("utf-8"))


class IndexTests(PmCase):
    """The index may only ever be an optimization: a hit it hides is the one unacceptable failure."""

    CORPUS = [
        "The Quick brown fox", "colour and color", "foobar fobar fbar", "abcabc abc def", "def alone", "abdef",
        "merge lock held", "merge conflict", "the merge lock", "MERGE LOCK", "M6-W4 D395: cache format 34",
        'a "quoted" phrase', "back\\slash and a.b*c", "tab\there", "   leading spaces", "trailing   ", "",
        "→ arrow ≈ 15 °F", "ÉCOLE école", "Straße STRASSE", "claſſ long s", "K kelvin sign word Kab", "日本語のテキスト",
        "x" * 500 + "needle" + "y" * 500, "aaaa", "aaa", "aa", "alternate one", "alternate two", "(parens) [brackets] {braces}",
        "1234 5678", "12:34Z and 2026-11-06", "ab\x01cd control", "_under_score_", "word-with-dash", "CamelCaseWord",
        "ᲐᲑᲒ georgian capitals", "ꭰꭱꭲ cherokee small", "ΣΊΣΥΦΟΣ σίσυφος", "ПРИВЕТ привет",
    ]
    PATTERNS = [
        r"abc\x00", r"\x00abc", r"a\x00bc|abc",
        "fox", "Quick", "quick", "colou?r", "fo?o?bar", "(abc)+", "(abc)?def", "(abc)*def", "(?:abc|xyz)def", "(?:abc|)def",
        "merge lock", "merge( lock)?", "merge(?= lock)", "merge(?! lock)", "(?<=the )merge", "(?<!the )merge", "^merge", "lock$",
        "^the", r"\bmerge\b", r"\Bmerg", '"quoted"', r"a\.b\*c", r"back\\slash", r"tab\there", "^   ", "   $", "^$", "→", "≈ 15", "°F",
        "ÉCOLE", "école", "Straße", "STRASSE", "日本語", "needle", "a{3}", "a{4}", "a{3,}", "(?i)merge", "(?i:merge) lock", "(?x) m e r g e",
        r"\(parens\)", r"\[brackets\]", r"\d{4}", r"\d\d:\d\dZ", "[0-9]+-[0-9]+", "alternate (one|two)", "alternate.*", ".*", ".", "",
        "ab.cd", r"(\w)\1", r"_under", "word-with", "Camel", "(one|two|three)", "(foo|bar)baz?", "the|quick", "abc|def", "x{500}needle",
        "(a)(b)(c)", "(?P<n>abc)(?P=n)", "(?:ab)c", "a(?:bc)", "ab(?:c)", "(?:a|b)cd", "abc(?#comment)def", "ab(?#split)c",
        "CLASS", "class", "claſſ", "KAB", "Kab", "აბგ", "ᲐᲑᲒ", "ꭰꭱꭲ", "ᎠᎡᎢ", "(?i)აბგ", "(?i:აბგ)", "σίσυφος", "ΣΊΣΥΦΟΣ", "привет", "ПРИВЕТ", "strasse",
    ]
    FLAGS = [[], ["-i"], ["-w"], ["-i", "-w"], ["-x"], ["-v"], ["-c"], ["-l"], ["-o"], ["-C1"]]

    def setUp(self):
        super().setUp()
        self.pm("init")
        self.pm("add", "doc", "whole", "A document with everything", "--body", "\n".join(self.CORPUS))
        # One record per line too, so the prefilter's record-level selection is what gets exercised.
        for index, line in enumerate(self.CORPUS):
            self.pm("add", "note", f"title {index}", "--body", line, "-s", f"next={line}")

    def grep_in_process(self, args):
        """About 1,500 searches: spawning each one would dominate the whole suite's run time."""
        output = io.StringIO()
        with mock.patch.dict(os.environ, {"PM_DB": str(self.store())}), contextlib.redirect_stdout(output), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                code = pm_module.main(["grep", *args])
            except pm_module.Fail:
                code = 2
        return code, output.getvalue()

    def test_index_and_scan_agree(self):
        checked = matched = 0
        for pattern in self.PATTERNS:
            for flags in self.FLAGS:
                args = [*flags, "--max-lines", "0", "--width", "0", "--", pattern]
                indexed = self.grep_in_process(args)
                self.assertEqual(indexed, self.grep_in_process(["--no-index", *args]), args)
                checked += 1
                matched += indexed[0] == 0
        self.assertGreater(checked, 500)
        self.assertGreater(matched, 400, "the corpus must actually exercise matches")

    def test_index_is_actually_used_for_literal_searches(self):
        database = sqlite3.connect(self.store())
        # Emptying the index makes every record invisible to it, which proves which path a search took.
        database.execute("INSERT INTO fts(fts) VALUES ('delete-all')")
        database.commit()
        database.close()
        self.fails("grep", "needle", code=1)
        self.assertIn("needle", self.pm("grep", "needle", "--no-index"))
        self.assertIn("needle", self.pm("grep", "n.{4}e"), "no usable literal, so it must scan")
        self.assertIn("needle", self.pm("grep", "-v", "zzzz", "--max-lines", "0", "--width", "0"), "inverted searches must scan")

    def test_edits_keep_the_index_current(self):
        ref = self.pm("add", "note", "indexme original", "--body", "bodyterm first").strip()
        self.pm("set", ref, "--body", "bodyterm second", "--title", "indexme changed", "-s", "owner=ownerterm")
        for pattern, expected in (("indexme changed", True), ("indexme original", False), ("bodyterm second", True),
                                  ("bodyterm first", False), ("ownerterm", True)):
            self.assertEqual(self.run_pm("grep", pattern).returncode, 0 if expected else 1, pattern)

    def test_store_without_an_index_still_searches(self):
        database = sqlite3.connect(self.store())
        for name in ("items_ai", "items_ad", "items_au"):
            database.execute(f"DROP TRIGGER {name}")
        database.execute("DROP TABLE fts")
        database.commit()
        database.close()
        self.assertIn("needle", self.pm("grep", "needle"))
        self.pm("log", "written without an index")
        self.assertIn("written without", self.pm("grep", "written without"))
        self.assertIn("none", self.pm("where"))

    def test_required_literals_never_demands_an_optional_part(self):
        def clauses(pattern):
            return pm_module.required_literals(pm_module.regex_parser().parse(pattern))
        self.assertEqual(clauses("hello"), [["hello"]])
        self.assertEqual(clauses("ab"), [])
        self.assertEqual(clauses("abc?def"), [["def"]])
        self.assertEqual(clauses("(abc)?def"), [["def"]])
        self.assertEqual(clauses("(abc)*"), [])
        self.assertEqual(clauses("(abc)+"), [["abc"]])
        self.assertEqual(clauses("(?:abc|xyz)"), [["abc", "xyz"]])
        self.assertEqual(clauses("(?:abc|x)"), [])
        self.assertEqual(clauses("(?:abc|)"), [])
        self.assertEqual(clauses("(?=abc)x"), [])
        self.assertEqual(clauses("(?!abc)x"), [])
        self.assertEqual(clauses("(a)|b"), [])
        self.assertEqual(clauses(r"foo\bbar"), [["foo"], ["bar"]])


class ExchangeTests(PmCase):
    def setUp(self):
        super().setUp()
        self.pm("init")

    def test_import_splits_on_headings_and_keeps_the_sequence_ahead(self):
        source = self.base / "DECISIONS.md"
        source.write_text("# Decisions\nPreamble.\n\n## D001 — First one\nBody one.\n\n## D007 — Second one\nBody two.\nMore.\n")
        split = r"^## (?P<ref>D\d+) — (?P<title>.*)$"
        self.assertIn("would import 2", self.pm("import", str(source), "--kind", "decision", "--split", split, "--dry-run"))
        self.fails("show", "D001")
        self.assertIn("imported 2", self.pm("import", str(source), "--kind", "decision", "--split", split, "--tag", "old"))
        self.assertIn("Body two.\nMore.", self.pm("show", "D007"))
        self.assertIn("First one", self.pm("grep", "First", "--tag", "old"))
        self.assertEqual(self.pm("add", "decision", "next").strip(), "D008")

    def test_import_keeps_text_the_pattern_matched_but_did_not_capture(self):
        source = self.base / "LOG.md"
        tail = "the worktree hub before replying"
        source.write_text(f"# Log\n- {'x' * 170} {tail}\n- short entry\ncontinuation line\n")
        self.assertIn("imported 2", self.pm("import", str(source), "--kind", "log", "--split", "^- (?P<title>.{0,160}).*$"))
        self.assertIn(tail, self.pm("grep", "-F", tail))
        self.assertIn("continuation line", self.pm("grep", "continuation"))

    def test_import_reports_what_it_left_out(self):
        source = self.base / "x.md"
        source.write_text("preamble\n## D5 unknown-middle -- Kept title\nbody\n")
        out = self.pm("import", str(source), "--kind", "decision", "--split", r"^## (?P<ref>D\d+) .*?-- (?P<title>.*)$")
        self.assertIn("9 characters before the first heading", out)
        self.assertRegex(out, r"\d+ heading characters")

    def test_import_fills_fields_and_dates_from_named_groups(self):
        source = self.base / "EXPERIMENTS.md"
        source.write_text("| run | change | val | verdict |\n|---|---|---|---|\n| exp_B | dropout 0.2 | 2.604 | worse |\n| exp A / 2 | history | 2.556 | same |\n")
        split = r"^\| (?P<title>[^|]+?) \| (?P<f_change>[^|]*?) \| (?P<f_val>[0-9.]+) \| (?P<f_verdict>[^|]*?) \|$"
        self.assertIn("imported 2", self.pm("import", str(source), "--kind", "exp", "--split", split))
        rows = self.pm("ls", "exp", "--fields", "val,verdict", "--sort", "val").splitlines()
        self.assertIn("exp A / 2", rows[0])
        self.assertIn("val=2.556 verdict=same", rows[0])
        self.assertIn("exp_B", rows[1])
        self.assertIn(":val:2.604", self.pm("grep", "-F", "2.604"))
        self.assertEqual(self.pm("grep", "-c", "-F", "2.604").strip(), "E001:1", "a captured column is not repeated in the body")
        self.assertNotIn(" |", self.pm("show", "E001"), "closing table markup is not kept as a body")

        dated = self.base / "dated.md"
        dated.write_text("- 2026-09-25 03:17 merged one\n- 2026-09-26 merged two\n")
        self.pm("import", str(dated), "--kind", "log", "--split", r"^- (?P<date>[0-9-]{10}(?: [0-9:]{5})?) (?P<title>.*)$")
        self.assertIn("2026-09-25T03:17:00Z", self.pm("show", "L001"))
        self.assertIn("2026-09-26T00:00:00Z", self.pm("show", "L002"))
        self.fails("grep", "merged", "--since", "2026-10-01", code=1)
        bad = self.base / "bad.md"
        bad.write_text("- 11-03 no year\n")
        self.assertIn("date", self.fails("import", str(bad), "--kind", "log", "--split", r"^- (?P<date>[0-9-]+) (?P<title>.*)$"))

    def test_import_takes_a_snapshot_that_undoes_it(self):
        self.pm("log", "before the import")
        source = self.base / "wrong.md"
        source.write_text("- wrong one\n- wrong two\n")
        out = self.pm("import", str(source), "--kind", "log", "--split", "^- (?P<title>.*)$", "--dry-run")
        self.assertFalse((self.data / "pm" / "backups").exists(), "a dry run writes nothing")
        out = self.pm("import", str(source), "--kind", "log", "--split", "^- (?P<title>.*)$")
        snapshot = re.search(r"snapshot before the import: (.*?) \(", out)[1]
        self.assertIn("wrong one", self.pm("grep", "wrong one"))
        self.pm("restore", snapshot)
        self.fails("grep", "wrong one", code=1)
        self.assertIn("before the import", self.pm("grep", "before the"))
        self.pm("import", str(source), "--kind", "log", "--split", "^- (?P<title>.*)$")
        self.pm("import", str(source), "--kind", "log", "--split", "^- (?P<title>.*)$")
        self.assertEqual(len(list((self.data / "pm" / "backups").glob("*.db"))), 4, "same-second snapshots must not collide")

    def test_export_and_backup_guard_their_targets(self):
        self.pm("add", "task", "PRI", "x", "--prio", "7")
        self.assertIn("- prio: 7", self.pm("export"))
        target = self.base / "out.md"
        self.pm("export", "--out", str(target))
        self.assertIn("exists", self.fails("export", "--out", str(target)))
        self.assertIn("inside the repository", self.run_pm("backup", str(self.repo / "x.db")).stderr)
        self.assertIn("inside the repository", self.run_pm("export", "--out", str(self.repo / "x.md")).stderr)
        self.assertEqual(self.run_pm("backup", str(self.base / "fine.db")).stderr, "")

    def test_import_is_all_or_nothing(self):
        source = self.base / "dups.md"
        source.write_text("## N1 one\nfirst\n## N2 two\nsecond\n## N1 again\nthird\n")
        self.assertIn("already exists", self.fails("import", str(source), "--kind", "note", "--split", r"^## (?P<ref>N\d) (?P<title>.*)$"))
        self.fails("show", "N1")
        self.assertIn("matched nothing", self.fails("import", str(source), "--kind", "note", "--split", "^nope$"))

    def test_export_contains_every_record(self):
        self.pm("add", "decision", "Exported decision", "--by", "user", "--tag", "m6", "--body", "with a body")
        self.pm("add", "note", "A note", "--about", "D001", "-s", "owner=me")
        markdown = self.pm("export")
        for text in ("# decision", "## D001 — Exported decision", "with a body", "- by: user", "- tags: m6", "- owner: me", "- about: D001"):
            self.assertIn(text, markdown)
        records = [json.loads(line) for line in self.pm("export", "--format", "jsonl").splitlines()]
        self.assertEqual({record["ref"] for record in records}, {"D001", "N001", "plan"})
        note = next(record for record in records if record["ref"] == "N001")
        self.assertEqual(note["fields"], {"owner": "me"})
        self.assertEqual(note["links"], [["about", "D001"]])
        target = self.base / "out.md"
        self.pm("export", "-k", "decision", "--out", str(target))
        self.assertNotIn("A note", target.read_text())

    def test_backup_restores_to_a_working_store(self):
        self.pm("log", "worth keeping")
        target = self.base / "snap.db"
        self.pm("backup", str(target))
        self.fails("backup", str(target))
        env = {**self.env, "PM_DB": str(target)}
        self.assertIn("worth keeping", self.pm("grep", "worth keeping", env=env))
        self.pm("log", "after the restore", env=env)
        self.assertIn("after the restore", self.pm("grep", "after the", env=env))

    def test_refused_when_the_schema_is_unknown(self):
        database = sqlite3.connect(self.store())
        database.execute("PRAGMA user_version=99")
        database.close()
        self.assertIn("schema 99", self.fails("resume"))

    def test_json_output_for_tools(self):
        self.pm("add", "task", "J-1", "json task", "-s", "owner=a", "--after", "J-0", "--status", "ready", "--prio", "2")
        self.pm("add", "note", "about j", "--about", "J-1")
        shown = json.loads(self.pm("show", "J-1", "--json"))
        self.assertEqual(shown["fields"]["owner"], "a")
        self.assertEqual(shown["links"], [["after", "J-0"]])
        self.assertEqual(shown["backlinks"][0]["src"], "N001")
        listed = json.loads(self.pm("ls", "task", "--json"))
        self.assertEqual(listed[0]["ref"], "J-1")
        self.assertEqual(listed[0]["prio"], 2)


class CommittedRecordsTests(PmCase):
    def setUp(self):
        super().setUp()
        self.pm("init")
        self.records = self.repo / ".pm-records"

    def commits(self, cwd=None):
        return int(self.git("rev-list", "--count", "--all", cwd=cwd).stdout)

    @contextlib.contextmanager
    def inside_repo(self):
        before = os.getcwd()
        os.chdir(self.repo)
        try:
            with mock.patch.dict(os.environ, self.env):
                yield
        finally:
            os.chdir(before)

    def clone(self, name="clone"):
        target = self.base / name
        self.git("clone", "-q", str(self.repo), str(target))
        self.git("config", "user.name", "t", cwd=target)
        self.git("config", "user.email", "t@example.invalid", cwd=target)
        return target

    def test_backup_commits_only_the_records_file(self):
        self.pm("log", "worth committing")
        (self.repo / "other.txt").write_text("someone's staged work\n")
        self.git("add", "other.txt")
        self.assertIn("on main", self.pm("backup"))
        self.assertEqual(self.git("show", "--name-only", "--format=", "HEAD").stdout.split(), [".pm-records"])
        self.assertEqual(self.git("status", "--porcelain").stdout, "A  other.txt\n", "staged work stays staged and uncommitted")

    def test_same_records_give_the_same_bytes_and_no_new_commit(self):
        # Enough rows that an unordered read could not land on the same order by chance.
        source = self.base / "many.md"
        source.write_text("".join(f"- entry {number}\n" for number in range(40)))
        self.pm("import", str(source), "--kind", "log", "--split", "^- (?P<title>.*)$")
        self.pm("backup")
        first, commits = self.records.read_bytes(), self.commits()
        self.assertIn("nothing to commit", self.pm("backup"))
        self.assertEqual((self.records.read_bytes(), self.commits()), (first, commits))
        self.pm("log", "twice")
        self.pm("backup")
        self.assertEqual(self.commits(), commits + 1)

    def test_repo_searches_cannot_reach_committed_records(self):
        self.pm("add", "decision", f"Decision about {SENTINEL}", "--body", f"Body with {SENTINEL} and non-ASCII — é")
        self.pm("backup")
        data = self.records.read_bytes()
        self.assertEqual(data[:1], b"\0", "a leading NUL marks the file as binary")
        self.assertGreaterEqual(min(data[1:].replace(b"\n", b"")), 0x80, "no ASCII but newlines, so no ASCII text can match")
        self.assertGreater(data.count(b"\n"), 2, "one row per line bounds what a chance hit could print")
        searches = [["grep", "-r", "--exclude-dir=.git", SENTINEL, "."], ["grep", "-ra", "--exclude-dir=.git", SENTINEL, "."],
                    ["git", "grep", SENTINEL], ["git", "grep", "-a", SENTINEL], ["grep", "-ra", "--exclude-dir=.git", "added", "."]]
        if shutil.which("rg"):
            searches += [["rg", "--no-config", SENTINEL, "."], ["rg", "-uuu", "--text", "--no-config", "--glob", "!.git", SENTINEL, "."]]
        for command in searches:
            result = subprocess.run(command, cwd=self.repo, capture_output=True)
            self.assertEqual((result.returncode, result.stdout), (1, b""), command)
        self.assertNotIn(SENTINEL, self.git("show", "HEAD").stdout, "a diff shows no record text either")
        self.assertIn(SENTINEL, self.pm("grep", SENTINEL))

    def test_fresh_clone_restores_every_record_and_its_history(self):
        self.pm("add", "decision", "First — with non-ASCII é", "--by", "user", "--tag", "m1", "--body", f"Body {SENTINEL}")
        self.pm("add", "decision", "Second", "--supersedes", "D001")
        self.pm("add", "task", "JOB", "A task", "--status", "ready", "--prio", "3", "-s", "owner=me", "--after", "OTHER")
        self.pm("add", "note", "About the job", "--about", "JOB")
        self.pm("set", "JOB", "--status", "running")
        self.pm("backup")
        clone = self.clone()
        self.assertIn("restored", self.pm("init", cwd=clone))
        original = self.data / "pm" / f"{(self.repo / '.git' / 'pm-store').read_text().split()[1]}.db"
        restored = self.data / "pm" / f"{(clone / '.git' / 'pm-store').read_text().split()[1]}.db"
        # From the schema, not pm's own list, so a table added later cannot be left out of the committed copy unnoticed.
        names = [row[0] for row in sqlite3.connect(original).execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'fts%' AND name NOT LIKE 'sqlite%'")]
        tables = [{table: sorted(map(repr, sqlite3.connect(path).execute(f"SELECT * FROM {table}"))) for table in names}
                  for path in (original, restored)]
        self.assertEqual(tables[0], tables[1])
        self.assertTrue(tables[1]["counters"] and tables[1]["links"] and tables[1]["revisions"], "the data must exercise every table")
        for command in (("export", "--format", "jsonl"), ("show", "JOB", "--history"), ("show", "D001"), ("ls", "--all"), ("next",)):
            self.assertEqual(self.pm(*command, cwd=clone), self.pm(*command), command)
        self.assertIn(SENTINEL, self.pm("grep", SENTINEL, cwd=clone), "the rebuilt index finds it")
        self.assertIn(SENTINEL, self.pm("grep", SENTINEL, "--no-index", cwd=clone))
        self.assertEqual(self.pm("add", "decision", "Third", cwd=clone).strip(), "D003", "IDs continue after a restore")
        self.assertEqual(self.pm("grep", "Third", cwd=clone).count("Third"), 1, "the index follows new records")
        self.assertEqual(len(list(self.data.glob("pm/*.db"))), 2, "a clone gets a store of its own")

    def test_backup_from_a_task_worktree_lands_in_the_main_checkout(self):
        self.git("commit", "-q", "--allow-empty", "-m", "base")
        task = self.base / "task"
        self.git("worktree", "add", "-q", "-b", "task", str(task))
        tip = self.git("rev-parse", "task").stdout
        self.pm("log", "recorded from a task", cwd=task)
        self.assertIn("on main", self.pm("backup", cwd=task))
        self.assertTrue(self.records.exists())
        self.assertFalse((task / ".pm-records").exists())
        self.assertEqual(self.git("rev-parse", "task").stdout, tip, "the task branch must not carry the file")
        self.git("rebase", "-q", "main", cwd=task)
        self.pm("log", "second", cwd=task)
        self.pm("backup", cwd=task)
        self.git("rebase", "-q", "main", cwd=task)
        self.assertEqual(self.git("status", "--porcelain", cwd=task).stdout, "", "a stale copy in a task stays clean")

    def test_failed_commit_leaves_the_checkout_as_it_was(self):
        self.pm("backup")
        before, commits = self.records.read_bytes(), self.commits()
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\necho hook says no >&2\nexit 1\n")
        hook.chmod(0o755)
        self.pm("log", "not committable")
        self.assertIn("hook says no", self.fails("backup"))
        self.assertEqual(self.records.read_bytes(), before)
        self.assertEqual((self.git("status", "--porcelain").stdout, self.commits()), ("", commits))
        hook.unlink()
        self.assertIn("on main", self.pm("backup"), "a refused commit must not read as foreign records afterwards")

    def test_failed_first_commit_removes_the_new_file(self):
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        self.fails("backup")
        self.assertFalse(self.records.exists())
        self.assertEqual(self.git("status", "--porcelain").stdout, "")

    def test_an_ignored_records_file_is_reported_and_removed(self):
        (self.repo / ".git" / "info" / "exclude").write_text(".pm-records\n")
        message = self.fails("backup")
        self.assertIn("could not commit", message)
        self.assertIn("ignored", message, "git add's explanation, not a later error about a missing path")
        self.assertFalse(self.records.exists())

    def test_matching_records_are_not_foreign_after_restoring_an_older_copy(self):
        copy = self.base / "copy.db"
        self.pm("backup", str(copy))
        self.pm("backup")
        self.pm("restore", str(copy))
        self.assertIn("nothing to commit", self.pm("backup"), "the bytes match, so no other clone wrote them")

    def test_a_busy_store_is_not_treated_as_damaged(self):
        self.pm("log", "still here")
        self.pm("backup")
        before = self.store().read_bytes()
        with self.inside_repo(), mock.patch.object(pm_module, "write_backup", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(sqlite3.OperationalError):
                pm_module.main(["restore"])
        self.assertEqual(self.store().read_bytes(), before)
        self.assertEqual(list(self.data.glob("pm/*.restoring")), [])

    def test_restore_reports_a_missing_source(self):
        self.assertIn("does not exist", self.fails("restore"), "nothing has been committed yet")
        self.assertIn("does not exist", self.fails("restore", str(self.base / "nope")))
        self.assertIn("plan", self.pm("ls", "doc"), "the store is untouched")

    def test_resume_survives_git_failing(self):
        self.git("commit", "-q", "--allow-empty", "-m", "base")
        self.pm("backup")
        with self.inside_repo(), contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch("subprocess.run", side_effect=FileNotFoundError(2, "No such file or directory")):
            pm_module.main(["resume"])
        self.assertIn("cannot ask Git", out.getvalue())
        head = self.git("rev-parse", "HEAD").stdout.strip()
        commit = self.repo / ".git" / "objects" / head[:2] / head[2:]
        commit.chmod(0o644)
        commit.write_bytes(b"damaged")
        self.assertIn("cannot ask Git", self.pm("resume"), "a Git failure must not read as never committed")

    def test_the_committed_copy_is_one_view_of_all_tables(self):
        self.pm("log", "something")
        outcome = []
        writer = sqlite3.connect(self.store(), timeout=0, isolation_level=None)
        self.addCleanup(writer.close)
        with self.inside_repo():
            db = pm_module.open_store()
            self.addCleanup(db.close)

            class WriteBetweenTables:
                def execute(self, sql, *args):
                    if "FROM counters" in sql:
                        try:
                            writer.execute("INSERT INTO counters VALUES ('Z', 1)")
                            outcome.append("written")
                        except sqlite3.OperationalError:
                            outcome.append("blocked")
                    return db.execute(sql, *args)

            pm_module.encode_records(WriteBetweenTables())
        self.assertEqual(outcome, ["blocked"])

    def test_detached_head_is_refused(self):
        self.git("commit", "-q", "--allow-empty", "-m", "base")
        self.git("checkout", "-q", "--detach")
        self.assertIn("no branch", self.fails("backup"))
        self.assertFalse(self.records.exists())

    def test_a_running_merge_is_not_disturbed(self):
        import fcntl
        with open(self.repo / ".git" / "agent-base.merge.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertIn("merge is validating", self.fails("backup"))
        self.assertFalse(self.records.exists())
        self.pm("backup")

    def test_backup_refuses_to_overwrite_records_from_elsewhere(self):
        self.pm("log", "shared start")
        self.pm("backup")
        clone = self.clone()
        self.pm("init", cwd=clone)
        self.pm("log", "only in the clone", cwd=clone)
        self.pm("backup", cwd=clone)
        self.pm("log", "only in the original")
        self.git("pull", "-q", "--no-rebase", str(clone), "main")
        self.assertIn("another clone", self.fails("backup"))
        self.assertIn("another clone", self.pm("resume"))
        self.assertIn("kept at", self.pm("restore"))
        self.assertIn("only in the clone", self.pm("grep", "only in"))
        self.fails("grep", "only in the original", code=1)
        self.assertNotIn("another clone", self.pm("resume"))
        self.pm("log", "carries on")
        self.assertIn("on main", self.pm("backup"), "restoring settles which records are current")

    def test_force_replaces_records_from_elsewhere(self):
        self.pm("backup")
        clone = self.clone()
        self.pm("init", cwd=clone)
        self.pm("log", "from the clone", cwd=clone)
        self.pm("backup", cwd=clone)
        self.git("pull", "-q", "--no-rebase", str(clone), "main")
        self.pm("log", "from the original")
        self.fails("backup")
        self.pm("backup", "--force")
        self.pm("init", cwd=self.clone("second"))
        self.assertIn("from the original", self.pm("grep", "from the", cwd=self.base / "second"))

    def test_damaged_records_are_refused_and_change_nothing(self):
        self.pm("log", "line one")
        self.pm("log", "line two")
        self.pm("backup")
        good = self.records.read_bytes()
        flip = bytes(value if value == 10 else value ^ 0x80 for value in range(256))
        lines = good[1:].translate(flip).split(b"\n")
        header = json.loads(lines[0])
        encode = lambda rows: b"\0" + b"\n".join(rows).translate(flip)
        cases = {
            "cut mid-line": good[:len(good) // 2],
            "cut on a line boundary": encode(lines[:-2] + [b""]),
            "empty": b"",
            "wrong first byte": b"\1" + good[1:],
            "not encoded": b"plain text\n",
            "a table that is not a record table": encode([lines[0], b'["fts_config", "other", 1]'] + lines[2:]),
            "row of the wrong shape": encode([lines[0], b'["items", 1]'] + lines[2:]),
            "row that is not JSON": encode([lines[0], b"{"] + lines[2:]),
            "row that is not a list": encode([lines[0], b"7"] + lines[2:]),
            "newer schema": encode([json.dumps({**header, "schema": 99}).encode()] + lines[1:]),
            "newer format": encode([json.dumps({**header, "pm_records": 99}).encode()] + lines[1:]),
        }
        before = self.pm("export", "--format", "jsonl")
        for name, data in cases.items():
            with self.subTest(name):
                bad = self.base / "bad"
                bad.write_bytes(data)
                self.assertIn("nothing changed", self.fails("restore", str(bad)).lower())
                self.assertEqual(self.pm("export", "--format", "jsonl"), before)
                self.assertEqual(list(self.data.glob("pm/*.restoring")), [])
        clone = self.clone()
        (clone / ".pm-records").write_bytes(cases["cut mid-line"])
        self.fails("init", cwd=clone)
        self.assertFalse((clone / ".git" / "pm-store").exists(), "a failed restore must not leave a pointer")

    def test_restore_rebuilds_a_missing_or_damaged_store(self):
        self.pm("log", "survives")
        self.pm("backup")
        store = self.store()
        store.unlink()
        self.assertIn("pm restore", self.fails("grep", "survives"))
        journal = Path(str(store) + "-journal")
        journal.write_bytes(b"stale")
        self.pm("restore")
        self.assertFalse(journal.exists(), "a stale journal must not be replayed into the new store")
        self.assertIn("survives", self.pm("grep", "survives"))
        store.write_bytes(b"not a database, not even close" * 1000)
        kept = re.search(r"kept at (.*?) \(", self.pm("restore"))[1]
        self.assertIn(b"not a database", Path(kept).read_bytes(), "the damaged file is kept, not destroyed")
        self.assertIn("survives", self.pm("grep", "survives"))

    def test_restore_can_undo_itself(self):
        self.pm("log", "kept in the commit")
        self.pm("backup")
        self.pm("log", "newer than the commit")
        kept = re.search(r"kept at (.*?) \(", self.pm("restore"))[1]
        self.fails("grep", "newer than", code=1)
        self.pm("restore", kept)
        self.assertIn("newer than", self.pm("grep", "newer than"))

    def test_an_older_committed_version_can_be_restored(self):
        self.pm("log", "the older state")
        self.pm("backup")
        self.pm("log", "the newer state")
        self.pm("backup")
        old = self.base / "old-records"
        old.write_bytes(subprocess.run(["git", "show", "HEAD~1:.pm-records"], cwd=self.repo, capture_output=True, check=True).stdout)
        self.pm("restore", str(old))
        self.assertIn("older", self.pm("grep", "the older"))
        self.fails("grep", "the newer", code=1)

    def test_resume_reports_how_far_the_records_have_got(self):
        self.assertIn("not committed yet", self.pm("resume"))
        self.pm("backup")
        text = self.pm("resume")
        self.assertIn("records committed just now", text)
        self.assertIn("only on this disk", text)
        remote = self.base / "remote.git"
        self.git("init", "-q", "--bare", "-b", "main", str(remote))
        self.git("remote", "add", "origin", str(remote))
        self.git("push", "-q", "-u", "origin", "main")
        self.assertNotIn("only on this disk", self.pm("resume"))
        self.assertNotIn("not pushed", self.pm("resume"))
        self.pm("log", "another")
        self.pm("backup")
        self.assertIn("not pushed yet", self.pm("resume"))
        self.git("push", "-q")
        self.assertNotIn("not pushed", self.pm("resume"))
        time.sleep(1.1)  # Timestamps have one-second resolution.
        self.pm("log", "after the commit")
        self.assertIn("1 changed since", self.pm("resume"))

    def test_subdir_projects_commit_beside_their_own_files(self):
        project = self.repo / "proj"
        project.mkdir()
        self.pm("init", "--subdir", cwd=project)
        self.pm("log", "in the subproject", cwd=project)
        self.pm("log", "at the root")
        self.pm("backup", cwd=project)
        self.assertTrue((project / ".pm-records").exists())
        self.assertFalse(self.records.exists())
        self.pm("backup")
        clone = self.clone()
        self.pm("init", "--subdir", cwd=clone / "proj")
        self.assertIn("in the subproject", self.pm("grep", "in the", cwd=clone / "proj"))
        self.fails("grep", "at the root", code=1, cwd=clone / "proj")

    def test_a_store_without_a_repository_needs_an_explicit_path(self):
        env = {**self.env, "PM_DB": str(self.base / "alone.db")}
        self.pm("init", env=env)
        self.assertIn("PATH", self.fails("backup", env=env))
        self.assertIn("FILE", self.fails("restore", env=env))
        self.assertIn("not committed to a repository", self.pm("resume", env=env))
        self.assertNotIn("committed copy", self.pm("where", env=env))
        self.assertIn(".pm-records", self.pm("where"))

    def test_git_history_and_resets_leave_the_live_store_alone(self):
        self.git("commit", "-q", "--allow-empty", "-m", "base")
        self.pm("backup")
        self.pm("log", "after the commit")
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.assertIn("after the commit", self.pm("grep", "after the"))


class BriefTests(PmCase):
    def test_brief_covers_every_command_and_kind_and_runs_without_a_store(self):
        text = self.pm("brief")
        for name in pm_module.COMMANDS:
            self.assertRegex(text, rf"\bpm {name}\b", f"the brief omits {name}")
        for kind in pm_module.KINDS:
            self.assertRegex(text, rf"\b{kind}\b")
        self.assertLess(len(text.splitlines()), 70, "the card has to fit in a brief")

    def test_the_card_names_a_path_that_works_from_here(self):
        self.assertIn(f"pm means {PM}", self.pm("brief"), "another project has no tools/pm.sh of its own")
        self.assertIn("pm means tools/pm.sh", self.pm("brief", cwd=ROOT))
        foreign = self.base / "copied" / "tools"
        foreign.mkdir(parents=True)
        (foreign / "pm.sh").write_text("#!/bin/sh\n")
        self.assertIn(f"pm means {PM}", self.pm("brief", cwd=foreign.parent), "an unrelated tools/pm.sh does not count")

    def test_the_cards_examples_actually_work(self):
        """The orchestrator copies these, so a drifted example is a bug."""
        self.pm("init")
        self.pm("add", "decision", "D012", "older decision the examples supersede")
        self.pm("add", "decision", "D018", "decision the examples read", "--body", "\n".join("x" * 70))
        (self.repo / "handoff.md").write_text("exact next steps\n")
        (self.repo / "env.md").write_text("machine facts\n")
        ran = 0
        for line in pm_module.BRIEF.splitlines():
            # Commands are indented; a line at the margin is prose that happens to start with "pm".
            for segment in re.split(r"\s{3,}", line.strip()) if line.startswith(" ") else ():
                if not segment.startswith("pm ") or any(mark in segment for mark in ("[", " REF", " FILE", " NAME")):
                    continue
                command, heredoc, _ = segment.partition("<<")
                result = self.run_pm(*shlex.split(command)[1:], stdin="text\n" if heredoc else None)
                self.assertIn(result.returncode, (0, 1), f"{segment}: {result.stderr}")
                self.assertNotIn("Traceback", result.stderr)
                ran += 1
        self.assertGreater(ran, 15)


if __name__ == "__main__":
    unittest.main()
