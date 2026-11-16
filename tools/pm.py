"""pm: project records for an orchestrating agent. Run `tools/pm.sh brief` for the command card; docs/PM.md has the design.

Single file and standard library only, so it can run from any repository by absolute path.
"""
import os
import re
import sqlite3
import sys
import time

BRIEF = """\
In this card, pm means tools/pm.sh.
pm keeps this project's records: plan, tasks, decisions, rules, notes, experiments, background
processes and the journal. It replaces ledger/state/decisions/notes Markdown files.
One store per project, shared by every worktree and kept outside the working tree, so it never
conflicts in a merge. `pm backup` commits an encoded copy that repo searches cannot match, so
search the records only through `pm grep`.
IDs and UTC timestamps are assigned for you. Every change keeps a revision. Records are not deleted:
close them with a status. Output is bounded by default.

AFTER A RESTART OR COMPACTION
  pm resume                         plan, rules, active and next tasks, processes, handoffs, recent log, commit state

SEARCH (rg-style regex, same flags as grep; exit 0 match, 1 none, 2 error; newest records first)
  pm grep 'cache format' -i -C2     -i -w -x -F -v -o -c -l -A N -B N -C N -m N, -e PAT (repeatable)
  pm grep 'ice|snow' -k decision --live --tag m6 --since 7d --status accepted --about TASK
  Output is REF:LINE:text, where LINE is a body line, `title`, or a field name (owner, next, ...).
  [status] follows the ref when it matters, so superseded decisions are visible as such.
  pm show D018 --lines 40-60        read around a hit; -n numbers lines; --history, --rev N for old text
  --since and --until use each record's last change. A search stops after --timeout seconds (10).

RECORD (long text: --body -  with a heredoc, or --body @path)
  pm log "FU3 merged b2b0c0c9" --about FU3
  pm add decision "Pits are never breached" --by user --supersedes D012 --tag water --body - <<'EOF'
  Why, what was rejected, the consequences. Quote the user verbatim.
  EOF
                                    decisions and log entries are append-only; --supersedes marks the old
                                    decision superseded, --amends links without changing its status
  pm add rule "No new agents until the user lifts the pause" --by user
  pm add note "Road covers terrain by 0.023 m" --tag followup --about WORLDGEN
                                    tags in use: handoff followup backlog relay watch question lesson gotcha fact idea
  pm add exp dev_mt2 "73 airports within 1,200 km" -s val=2.401 -s T=2.29 -s verdict="big gain" --tag day0
  pm add doc environment "Machine facts" --body @env.md     long-lived named documents

TASKS (planned=needs a brief, ready, running, paused, blocked, done, dropped; --prio: lower runs sooner)
  pm add task DU-3 "Unify the CLI boilerplate" --status ready --prio 2 --after DU-2 -s brief=docs/tasks/DU.md
  pm set DU-3 --status running -s owner=a19f -s where=wt/du-3 -s next="merge, then verify"
  pm set DU-3 --status done -s result=b775702b
  pm next                           runnable tasks in priority order, then what the rest wait for
  pm add task M6 "Ice at tile level" --tag milestone      pm ls task --tag milestone --all

THE PLAN (always in `pm resume`: phase, what is in flight, exact resume steps. Keep it short)
  pm set plan --body - <<'EOF'
  ...
  EOF

HANDOFFS AND BACKGROUND PROCESSES
  pm add note "DU-3 paused at step 4" --tag handoff --about DU-3 --body @handoff.md    resume lists it until closed
  pm add proc ctx_watch "Context watcher" -s cmd="python3 tools/ctx_watch.py 450" -s pid=4481
                                    resume checks each pid against its cmd; a shell handle shows [unverified]

LIST, CHANGE, MOVE
  pm ls [KIND] [--all] [--status S] [--tag T] [--since 2d] [--about REF] [--limit N] [--json]
  pm ls exp --fields val,T,verdict --sort val     (live records by default; --all adds closed ones)
  pm set REF [--title T] [--body B] [--append TEXT] [--status S] [--tag X] [--untag X] [-s k=v] [-s k=]
  pm show REF [--json]
  pm export [--format md|jsonl] [--out FILE]
  pm backup                         commit the records to this repository, at every milestone
  pm backup PATH                    or copy the store to a file
  pm restore [FILE]                 replace the store with the committed records, or a copy
  pm import FILE --kind decision --split '^## (?P<ref>D[0-9]+) — (?P<title>.*)$'
                                    named groups: ref, title, date (ISO), f_NAME for a field; --dry-run first
  pm init                           once per repository
  pm init --subdir                  a separate store for this project inside a larger repository
  pm init --attach NAME             use a store already on this machine; a fresh clone's pm init restores its records
  pm where                          location and counts
  pm brief                          this card

Kinds: decision task note rule log exp proc doc. Refs are case-insensitive.
"""


class Kind:
    def __init__(self, prefix, statuses, closed="", quiet=None, named=False):
        self.prefix = prefix
        self.statuses = statuses.split()
        self.closed = set(closed.split())
        # A status too routine to print on every search hit.
        self.quiet = quiet
        # Records usually have a chosen name, so `pm add KIND NAME TITLE` is expected.
        self.named = named


KINDS = {
    "decision": Kind("D", "accepted proposed superseded rejected", "superseded rejected", "accepted"),
    "task": Kind("T", "planned ready running paused blocked done dropped", "done dropped", named=True),
    "note": Kind("N", "open closed", "closed", "open"),
    "rule": Kind("R", "active retired", "retired", "active"),
    "log": Kind("L", "logged", "", "logged"),
    # Runs are usually catalogued as they finish, and finished ones stay live: the record of what
    # was tried is the point of the kind.
    "exp": Kind("E", "done planned running dropped", "dropped", "done", named=True),
    "proc": Kind("P", "armed stopped", "stopped", named=True),
    "doc": Kind("", "current retired", "retired", "current", named=True),
}
ALL_STATUSES = sorted({status for kind in KINDS.values() for status in kind.statuses})
APPEND_ONLY = {"decision", "log"}
RELATIONS = ("supersedes", "amends", "after", "about")
RELATION_INVERSE = {"supersedes": "superseded by", "amends": "amended by", "after": "blocks"}
REF_RE = re.compile(r"[A-Za-z0-9][\w.\-]*\Z")
NAME_RE = re.compile(r"[\w.\-]+\Z")
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2})(:\d{2})?Z?)?\Z")
STAMP = "%Y-%m-%dT%H:%M:%SZ"

SCHEMA = """
CREATE TABLE items(
  id INTEGER PRIMARY KEY,
  ref TEXT NOT NULL UNIQUE COLLATE NOCASE,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  live INTEGER NOT NULL,
  title TEXT NOT NULL,
  body TEXT NOT NULL DEFAULT '',
  tags TEXT NOT NULL DEFAULT '',
  author TEXT NOT NULL DEFAULT '',
  prio INTEGER,
  fields TEXT NOT NULL DEFAULT '{}',
  extra TEXT NOT NULL DEFAULT '',
  created TEXT NOT NULL,
  updated TEXT NOT NULL);
CREATE INDEX items_kind ON items(kind, live, status);
CREATE TABLE links(
  src TEXT NOT NULL COLLATE NOCASE, rel TEXT NOT NULL, dst TEXT NOT NULL COLLATE NOCASE,
  PRIMARY KEY(src, rel, dst)) WITHOUT ROWID;
CREATE INDEX links_dst ON links(dst, rel);
CREATE TABLE revisions(
  id INTEGER PRIMARY KEY, ref TEXT NOT NULL COLLATE NOCASE, at TEXT NOT NULL, author TEXT NOT NULL, snapshot BLOB NOT NULL);
CREATE INDEX revisions_ref ON revisions(ref);
CREATE TABLE counters(prefix TEXT PRIMARY KEY, next INTEGER NOT NULL) WITHOUT ROWID;
"""
FTS_SCHEMA = """
CREATE VIRTUAL TABLE fts USING fts5(title, body, extra, content='items', content_rowid='id', tokenize='trigram');
CREATE TRIGGER items_ai AFTER INSERT ON items BEGIN
  INSERT INTO fts(rowid, title, body, extra) VALUES (new.id, new.title, new.body, new.extra);
END;
CREATE TRIGGER items_ad AFTER DELETE ON items BEGIN
  INSERT INTO fts(fts, rowid, title, body, extra) VALUES ('delete', old.id, old.title, old.body, old.extra);
END;
CREATE TRIGGER items_au AFTER UPDATE OF title, body, extra ON items BEGIN
  INSERT INTO fts(fts, rowid, title, body, extra) VALUES ('delete', old.id, old.title, old.body, old.extra);
  INSERT INTO fts(rowid, title, body, extra) VALUES (new.id, new.title, new.body, new.extra);
END;
"""
SCHEMA_VERSION = 1
RECORDS_FILE = ".pm-records"
RECORDS_FORMAT = 1
RECORD_TABLES = {"items": "id", "links": "src, rel, dst", "revisions": "id", "counters": "prefix"}
SHOW_LINES, SHOW_CHARS = 400, 40000
PLAN_SEED = "Empty. Record the phase, what is in flight and the exact resume steps: pm set plan --body -"


class Fail(Exception):
    """A user-facing error: printed without a traceback, exit status 2."""


def now():
    return time.strftime(STAMP, time.gmtime())


def when(text):
    """Accept 7d, 6h or 30m back from now, or an ISO date; stamps compare as strings."""
    match = re.fullmatch(r"(\d+)([dhm])", text)
    if match:
        seconds = int(match[1]) * {"d": 86400, "h": 3600, "m": 60}[match[2]]
        return time.strftime(STAMP, time.gmtime(time.time() - seconds))
    if not DATE_RE.match(text):
        raise Fail(f"expected 7d, 6h, 30m or an ISO date, got {text!r}")
    return text.replace(" ", "T").rstrip("Z")


def full_stamp(text):
    match = DATE_RE.match(text.strip())
    if not match:
        raise Fail(f"an imported date must look like 2026-11-06 or 2026-11-06T15:15Z, got {text!r}")
    return f"{match[1]}T{match[2] or '00:00'}{match[3] or ':00'}Z"


def age(stamp):
    import calendar
    try:
        then = calendar.timegm(time.strptime(stamp, STAMP))
    except ValueError:
        return stamp
    seconds = max(0, time.time() - then)
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= size:
            return f"{int(seconds // size)}{unit} ago"
    return "just now"


def clip(text, width):
    text = " ".join(text.split("\n"))
    return text if not width or len(text) <= width else text[:width - 1] + "…"


# ---------------------------------------------------------------- store location
def git_location(start):
    """(top of the working tree, shared .git directory), also from a linked worktree. No subprocess:
    this runs on every call."""
    path = os.path.abspath(start)
    while True:
        dot_git = os.path.join(path, ".git")
        if os.path.isdir(dot_git):
            return path, dot_git
        if os.path.isfile(dot_git):
            with open(dot_git, encoding="utf-8") as source:
                text = source.read()
            if text.startswith("gitdir:"):
                gitdir = os.path.normpath(os.path.join(path, text[7:].strip()))
                pointer = os.path.join(gitdir, "commondir")
                if os.path.isfile(pointer):
                    with open(pointer, encoding="utf-8") as source:
                        return path, os.path.normpath(os.path.join(gitdir, source.read().strip()))
                return path, gitdir
        parent = os.path.dirname(path)
        if parent == path:
            return None, None
        path = parent


def data_root():
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "pm")


def require_repo():
    top, common = git_location(os.getcwd())
    if not top:
        raise Fail("not inside a Git repository; cd into the project (or set PM_DB to a store file)")
    return top, common


def read_pointers(common):
    """Map of repository-relative scope to store name, from .git/pm-store. Usually one entry, ".".
    A repository holding several projects has one per project, and relative scopes make a task
    worktree resolve the same way as the main checkout."""
    try:
        with open(os.path.join(common, "pm-store"), encoding="utf-8") as source:
            return dict(line.rstrip("\n").split("\t", 1) for line in source if "\t" in line)
    except FileNotFoundError:
        return {}


def covering_scope(top, pointers):
    scope = os.path.relpath(os.getcwd(), top)
    while scope not in pointers:
        if scope == ".":
            # Never create on demand: a stray cwd would quietly start a second, empty ledger.
            if pointers:
                raise Fail(f"no store covers this directory; this repository has stores for: {', '.join(sorted(pointers))}. "
                           "cd into one, or run `pm init --subdir` here")
            raise Fail("this repository has no store yet; run `pm init` (`pm init --subdir` for one project in a larger repository)")
        scope = os.path.dirname(scope) or "."
    return scope


def store_path():
    override = os.environ.get("PM_DB")
    if override:
        return override
    top, common = require_repo()
    pointers = read_pointers(common)
    return os.path.join(data_root(), pointers[covering_scope(top, pointers)] + ".db")


def records_location(top, common, scope):
    """(main checkout, committed records file). Always the main checkout: a task branch committing
    this file would conflict with main on merge, and it cannot be merged by hand."""
    root = os.path.dirname(common) if os.path.basename(common) == ".git" else top
    return root, os.path.normpath(os.path.join(root, scope, RECORDS_FILE))


def current_records():
    top, common = require_repo()
    return records_location(top, common, covering_scope(top, read_pointers(common)))


def warn_if_in_repo(path):
    top, _ = git_location(os.getcwd())
    if top and os.path.abspath(path).startswith(top + os.sep):
        print(f"[pm] warning: {path} is inside the repository, where repo searches can reach it", file=sys.stderr)


def connect(path):
    db = sqlite3.connect(path, timeout=20, isolation_level=None)
    db.row_factory = sqlite3.Row
    return db


def open_valid(path):
    db = connect(path)
    try:
        version = db.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.DatabaseError as exc:
        raise Fail(f"{path}: {exc}") from None
    if version != SCHEMA_VERSION:
        raise Fail(f"{path} has schema {version}; this pm expects {SCHEMA_VERSION}")
    return db


def open_store():
    path = store_path()
    if not os.path.exists(path):
        raise Fail(f"store file is missing: {path}\n`pm restore` rebuilds it from the committed records, or `pm init --attach NAME --force` points this directory at another store.")
    return open_valid(path)


def write_txn(db):
    # Claim the write lock up front. Upgrading a read transaction fails at once under
    # contention, without honoring the busy timeout, which parallel agents would hit.
    db.execute("BEGIN IMMEDIATE")


def create_store(path):
    # Default rollback journal, not WAL: readers need no write access, so a sandboxed agent can
    # still search, and the store stays a single file that is simple to copy and restore.
    os.makedirs(os.path.dirname(os.path.abspath(path)), mode=0o700, exist_ok=True)
    db = connect(path)
    db.executescript(f"BEGIN IMMEDIATE;{SCHEMA}COMMIT;")
    try:
        db.executescript(f"BEGIN IMMEDIATE;{FTS_SCHEMA}COMMIT;")
    except sqlite3.OperationalError:
        # SQLite before 3.34 has no trigram tokenizer. Search still works; it scans.
        if db.in_transaction:
            db.execute("ROLLBACK")
    write_txn(db)
    add_item(db, "doc", "plan", "Current plan", PLAN_SEED)
    # Last, so a store whose creation was interrupted is refused instead of half-working.
    db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    db.execute("COMMIT")
    return db


# ---------------------------------------------------------------- writing records
def text_arg(value):
    """--body accepts literal text, - for stdin, or @path. Only an explicit - ever reads stdin:
    an agent's shell may hold a stdin pipe open forever, so reading it by default would hang."""
    if value is None or (value != "-" and not value.startswith("@")):
        return None if value is None else normalize(value)
    if value == "-":
        text = sys.stdin.buffer.read()
    else:
        try:
            with open(value[1:], "rb") as source:
                text = source.read()
        except OSError as exc:
            raise Fail(f"cannot read {value[1:]}: {exc.strerror}") from None
    text = normalize(text.decode("utf-8", "replace"))
    if not text:
        # A failed command substitution or an empty file must not wipe a plan; --body '' still can.
        raise Fail("the input is empty; nothing changed")
    return text


def normalize(text):
    # The trigram tokenizer stops at NUL, which would hide the rest of the text from indexed search.
    return text.replace("\r\n", "\n").replace("\0", "\ufffd").strip("\n")


def split_title(text):
    first, _, rest = normalize(text).partition("\n")
    return first.strip(), rest.strip("\n")


def get_item(db, ref):
    row = db.execute("SELECT * FROM items WHERE ref = ?", (ref,)).fetchone()
    if row is None:
        raise Fail(f"no record {ref!r}; try: pm grep {ref!r}, or pm ls --all")
    return row


def out_links(db, ref):
    return [(row[0], row[1]) for row in db.execute("SELECT rel, dst FROM links WHERE src = ? ORDER BY rel, dst", (ref,))]


def render_extra(ref, tags, fields, links):
    """Searchable lines beyond title and body, shown as REF:key:value on a hit. Status and author
    stay out: searching for "open" or "user" would otherwise match nearly every record."""
    lines = [f"ref: {ref}"]
    if tags:
        lines.append(f"tags: {tags}")
    lines.extend(f"{rel}: {dst}" for rel, dst in links)
    lines.extend(f"{key}: {clip(str(value), 0)}" for key, value in fields.items())
    return "\n".join(lines)


def check_status(kind, status):
    if status not in KINDS[kind].statuses:
        raise Fail(f"{kind} status must be one of: {', '.join(KINDS[kind].statuses)}")


def is_live(kind, status):
    return 0 if status in KINDS[kind].closed else 1


def next_ref(db, kind):
    prefix = KINDS[kind].prefix
    if not prefix:
        raise Fail(f"a {kind} needs an explicit name: pm add {kind} NAME \"Title\"")
    row = db.execute("SELECT next FROM counters WHERE prefix = ?", (prefix,)).fetchone()
    number = row[0] if row else 1
    while True:
        ref = f"{prefix}{number:03d}"
        number += 1
        if not db.execute("SELECT 1 FROM items WHERE ref = ?", (ref,)).fetchone():
            break
    db.execute("INSERT OR REPLACE INTO counters VALUES (?, ?)", (prefix, number))
    return ref


def bump_counter(db, kind, ref):
    """An explicit D398 must keep the automatic sequence ahead of it, so imports never collide later."""
    prefix = KINDS[kind].prefix
    match = re.fullmatch(re.escape(prefix) + r"(\d+)", ref, re.I) if prefix else None
    if match:
        db.execute("INSERT INTO counters VALUES (?, ?) ON CONFLICT(prefix) DO UPDATE SET next = max(next, excluded.next)",
                   (prefix, int(match[1]) + 1))


def add_item(db, kind, ref, title, body="", status=None, tags="", author="", prio=None, fields=None, links=(), stamp=None):
    import json
    status = status or KINDS[kind].statuses[0]
    check_status(kind, status)
    if ref is None:
        ref = next_ref(db, kind)
    else:
        if not REF_RE.match(ref):
            raise Fail(f"bad ref {ref!r}: use letters, digits, '.', '_' and '-'")
        if db.execute("SELECT 1 FROM items WHERE ref = ?", (ref,)).fetchone():
            raise Fail(f"{ref} already exists; change it with: pm set {ref}")
        bump_counter(db, kind, ref)
    fields = fields or {}
    stamp = stamp or now()
    db.execute("INSERT INTO items(ref, kind, status, live, title, body, tags, author, prio, fields, extra, created, updated) "
               "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (ref, kind, status, is_live(kind, status), title, body, tags, author, prio, json.dumps(fields, ensure_ascii=False),
                render_extra(ref, tags, fields, links), stamp, stamp))
    for rel, dst in links:
        db.execute("INSERT OR IGNORE INTO links VALUES (?, ?, ?)", (ref, rel, dst))
    return ref


def snapshot(db, row, author):
    import json
    import zlib
    keep = {key: row[key] for key in ("title", "body", "status", "tags", "author", "prio", "fields", "updated")}
    db.execute("INSERT INTO revisions(ref, at, author, snapshot) VALUES (?, ?, ?, ?)",
               (row["ref"], now(), author, zlib.compress(json.dumps(keep, ensure_ascii=False).encode())))


def update_item(db, ref, author="", links_add=(), links_del=(), **changes):
    """The single path for changing a record: keeps a revision and rebuilds the searchable lines.
    A request that changes nothing records nothing, and returns False."""
    import json
    row = get_item(db, ref)
    ref = row["ref"]
    known = {(rel, dst.lower()) for rel, dst in out_links(db, ref)}
    links_add = [link for link in links_add if (link[0], link[1].lower()) not in known]
    links_del = [link for link in links_del if (link[0], link[1].lower()) in known]
    changes = {column: value for column, value in changes.items() if row[column] != value}
    if not changes and not links_add and not links_del:
        return False
    snapshot(db, row, author)
    for rel, dst in links_del:
        db.execute("DELETE FROM links WHERE src = ? AND rel = ? AND dst = ?", (ref, rel, dst))
    for rel, dst in links_add:
        db.execute("INSERT OR IGNORE INTO links VALUES (?, ?, ?)", (ref, rel, dst))
    fields = json.loads(changes.get("fields", row["fields"]))
    if "status" in changes:
        changes["live"] = is_live(row["kind"], changes["status"])
    changes["extra"] = render_extra(ref, changes.get("tags", row["tags"]), fields, out_links(db, ref))
    changes["updated"] = now()
    sets = ", ".join(f"{column} = ?" for column in changes)
    db.execute(f"UPDATE items SET {sets} WHERE ref = ?", (*changes.values(), ref))
    return True


def parse_refs(values):
    return [part for value in values or () for part in value.split(",") if part]


def canonical(db, ref):
    row = db.execute("SELECT ref FROM items WHERE ref = ?", (ref,)).fetchone()
    return row[0] if row else ref


def wanted_links(db, a):
    """Links from --after/--about (may name a record that does not exist yet, such as a future
    task) and --supersedes/--amends (a typo there would corrupt the history, so they must exist)."""
    links = []
    for rel in RELATIONS:
        for ref in parse_refs(getattr(a, rel, None)):
            if rel in ("supersedes", "amends"):
                ref = get_item(db, ref)["ref"]
            links.append((rel, canonical(db, ref)))
    return links


def supersede_targets(db, source, kind, links, author):
    for rel, target in links:
        if rel != "supersedes":
            continue
        if kind != "decision":
            raise Fail("only a decision can supersede another decision")
        if target.lower() == source.lower():
            raise Fail(f"{target} cannot supersede itself")
        row = get_item(db, target)
        if row["kind"] != "decision":
            raise Fail(f"--supersedes applies to decisions; {target} is a {row['kind']}")
        update_item(db, target, author=author, status="superseded")


def parse_fields(pairs):
    fields = {}
    for pair in pairs or ():
        key, sep, value = pair.partition("=")
        if not sep or not NAME_RE.match(key):
            raise Fail(f"expected key=value, got {pair!r}")
        fields[key] = value
    return fields


def parse_tags(values):
    tags = [tag for value in values or () for tag in value.replace(",", " ").split()]
    for tag in tags:
        if not NAME_RE.match(tag):
            raise Fail(f"bad tag {tag!r}")
    return tags


def resolve_kind(name):
    if name.lower() not in KINDS:
        raise Fail(f"unknown kind {name!r}; kinds: {' '.join(KINDS)}")
    return name.lower()


# ---------------------------------------------------------------- commands: setup and overview
def list_stores():
    try:
        return sorted(entry[:-3] for entry in os.listdir(data_root()) if entry.endswith(".db"))
    except FileNotFoundError:
        return []


def cmd_init(a):
    override = os.environ.get("PM_DB")
    if override:
        warn_if_in_repo(override)
        existed = os.path.exists(override)
        (open_valid if existed else create_store)(override).close()
        print(f"[pm] {'attached to existing' if existed else 'created'} store: {override}")
        return 0
    top, common = require_repo()
    scope = os.path.relpath(os.getcwd(), top) if a.subdir else "."
    pointers = read_pointers(common)
    restored = False
    current = pointers.get(scope)
    if current and not a.attach:
        print(f"[pm] already initialized: {os.path.join(data_root(), current + '.db')}")
        return 0
    if not os.access(common, os.W_OK):
        raise Fail(f"cannot write the store pointer to {common}")
    if a.attach:
        if not NAME_RE.match(a.attach):
            raise Fail(f"bad store name {a.attach!r}")
        if current and current != a.attach and not a.force:
            raise Fail(f"this directory already uses store {current}; --force repoints it, and the old store stays on disk")
        name = a.attach
        path = os.path.join(data_root(), name + ".db")
        if not os.path.exists(path):
            # Attach never creates: a typo here would otherwise start an empty ledger and report success.
            raise Fail(f"no store named {name}; stores here: {', '.join(list_stores()) or 'none'}")
        open_valid(path).close()
    else:
        # The random part keeps two repositories with one directory name apart. The pointer, not the
        # path, is the identity, so moving the repository does not orphan its records.
        parts = [os.path.basename(top) or "project"] + ([] if scope == "." else [scope])
        name = f"{re.sub(r'[^A-Za-z0-9._-]', '_', '-'.join(parts))}-{os.urandom(3).hex()}"
        path = os.path.join(data_root(), name + ".db")
        committed = records_location(top, common, scope)[1]
        if os.path.exists(committed):
            restore_store(path, committed)
            restored = True
        else:
            create_store(path).close()
    pointers[scope] = name
    pointer = os.path.join(common, "pm-store")
    with open(pointer + ".tmp", "w", encoding="utf-8") as sink:
        sink.write("".join(f"{key}\t{value}\n" for key, value in sorted(pointers.items())))
    os.replace(pointer + ".tmp", pointer)
    verb = "attached to" if a.attach else "restored the committed records into" if restored else "created"
    print(f"[pm] {verb} store: {path}")
    return 0


def cmd_where(a, db):
    print(f"store: {store_path()}")
    print(f"size:  {os.path.getsize(store_path()) / 1e6:.1f} MB")
    if not os.environ.get("PM_DB"):
        print(f"committed copy: {current_records()[1]}")
    indexed = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'fts'").fetchone()
    print(f"index: {'trigram' if indexed else 'none (SQLite without the trigram tokenizer; search scans)'}")
    for row in db.execute("SELECT kind, count(*), sum(live) FROM items GROUP BY kind ORDER BY kind"):
        print(f"{row[0]:10s}{row[1]:7d} records, {row[2]} live")
    return 0


def cmd_brief(a):
    mine = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pm.sh")
    # A project running pm from another checkout has no tools/pm.sh for the card's commands to reach.
    local = os.path.exists("tools/pm.sh") and os.path.samefile("tools/pm.sh", mine)
    print(BRIEF if local else BRIEF.replace("tools/pm.sh", mine, 1), end="")
    return 0


def field_text(row, keys=("owner", "where", "brief", "next", "result")):
    import json
    fields = json.loads(row["fields"])
    return "".join(f" {key}={fields[key]}" for key in keys if fields.get(key))


def waiting_on(db, row):
    unmet = []
    for link in db.execute("SELECT dst FROM links WHERE src = ? AND rel = 'after'", (row["ref"],)):
        target = db.execute("SELECT status FROM items WHERE ref = ?", (link[0],)).fetchone()
        if target is None:
            unmet.append(f"{link[0]} (no such record)")
        elif target[0] != "done":
            unmet.append(f"{link[0]} ({target[0]})")
    return unmet


def task_queue(db):
    rows = db.execute("SELECT * FROM items WHERE kind = 'task' AND status IN ('ready', 'planned') "
                      "ORDER BY status = 'planned', prio IS NULL, prio, id").fetchall()
    runnable, waiting = [], []
    for row in rows:
        unmet = waiting_on(db, row)
        (waiting if unmet else runnable).append((row, unmet))
    return runnable, waiting


def cmd_resume(a, db):
    width = a.width
    wrote = db.execute("SELECT max(updated) FROM items").fetchone()[0]
    print(f"== pm resume  {now()}  last write {age(wrote)}  store {os.path.basename(store_path())}")

    plan = db.execute("SELECT body, updated FROM items WHERE ref = 'plan'").fetchone()
    if plan:
        print(f"\n== plan (updated {age(plan['updated'])}; change with: pm set plan --body -)")
        print_bounded(plan["body"].split("\n"), "plan")

    def section(title, rows, render):
        rows = list(rows)
        if rows:
            print(f"\n== {title}")
            for row in rows:
                print(render(row))

    section("rules in force (pm show R… for the verbatim quote)",
            db.execute("SELECT * FROM items WHERE kind = 'rule' AND live = 1 ORDER BY id"),
            lambda row: clip(f"{row['ref']} {row['title']}", width * 2))
    section("active tasks",
            db.execute("SELECT * FROM items WHERE kind = 'task' AND status IN ('running', 'paused', 'blocked') "
                       "ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'paused' THEN 1 ELSE 2 END, prio IS NULL, prio, id"),
            lambda row: clip(f"{row['ref']} [{row['status']}] {row['title']}{field_text(row)}", width))
    runnable, waiting = task_queue(db)
    section("next up (pm next)", runnable[:a.queue],
            lambda pair: clip(f"{pair[0]['ref']} [{pair[0]['status']}] {pair[0]['title']}{field_text(pair[0], ('brief',))}", width))
    if len(runnable) > a.queue:
        print(f"… {len(runnable) - a.queue} more")
    if waiting:
        print(f"waiting on other tasks: {len(waiting)} (pm next)")
    section("experiments running",
            db.execute("SELECT * FROM items WHERE kind = 'exp' AND status = 'running' ORDER BY id"),
            lambda row: clip(f"{row['ref']} {row['title']}", width))
    section("processes to keep armed (re-arm any that died)",
            db.execute("SELECT * FROM items WHERE kind = 'proc' AND live = 1 ORDER BY id"),
            lambda row: clip(f"{row['ref']} {row['title']} {proc_state(row)}{field_text(row, ('cmd', 'handle'))}", width))
    def open_notes(*tags):
        tagged = " OR ".join(f"instr(' ' || tags || ' ', ' {tag} ')" for tag in tags)
        return db.execute(f"SELECT * FROM items WHERE kind = 'note' AND live = 1 AND ({tagged}) ORDER BY id DESC LIMIT 30")

    section("open handoffs", open_notes("handoff"), lambda row: clip(f"{row['ref']} {row['title']}", width))
    section("watch items and open questions", open_notes("watch", "question"),
            lambda row: clip(f"{row['ref']} {row['title']}", width))
    logs = db.execute("SELECT * FROM items WHERE kind = 'log' ORDER BY id DESC LIMIT ?", (a.logs,)).fetchall()
    section("recent log (newest last)", reversed(logs),
            lambda row: clip(f"{row['created'][5:16]}Z {row['title']}", width))

    print("\n== more")
    counts = {}
    for row in db.execute("SELECT tags FROM items WHERE kind = 'note' AND live = 1"):
        for tag in row[0].split() or ["untagged"]:
            counts[tag] = counts.get(tag, 0) + 1
    if counts:
        print("open notes: " + " ".join(f"{tag}={n}" for tag, n in sorted(counts.items())) + "  (pm ls note --tag TAG)")
    docs = db.execute("SELECT ref, length(body) FROM items WHERE kind = 'doc' AND live = 1 AND ref != 'plan' ORDER BY ref").fetchall()
    if docs:
        print("docs: " + " ".join(f"{row[0]}({row[1] // 1000}k)" for row in docs) + "  (pm show NAME)")
    decisions = db.execute("SELECT count(*) FROM items WHERE kind = 'decision'").fetchone()[0]
    print(f"decisions: {decisions}  (pm grep PATTERN -k decision --live)")
    print(backup_note(db))
    return 0


def backup_note(db):
    """Whether the records have reached Git and left this disk. Only resume pays for the subprocesses."""
    import subprocess
    if os.environ.get("PM_DB"):
        return "PM_DB is set: this store is not committed to a repository"
    root, path = current_records()
    rel = os.path.relpath(path, root)

    def git(*args):
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)

    try:
        last = git("log", "-1", "--format=%ct", "--", rel)
        ahead = git("rev-list", "--count", "@{upstream}..HEAD", "--", rel)
    except OSError as exc:
        return f"cannot ask Git about the committed records: {exc.strerror}"
    if last.returncode and not git("rev-parse", "-q", "--verify", "HEAD").returncode:
        return f"cannot ask Git about the committed records: {last.stderr.strip()}"
    if last.returncode or not last.stdout.strip():  # An unborn branch fails here too.
        return "records are not committed yet (pm backup)"
    committed = time.strftime(STAMP, time.gmtime(int(last.stdout)))
    changed = db.execute("SELECT count(*) FROM items WHERE updated > ?", (committed,)).fetchone()[0]
    note = f"records committed {age(committed)}" + (f", {changed} changed since" if changed else "")
    if ahead.returncode:
        note += "; this branch has no upstream, so they are only on this disk"
    elif ahead.stdout.strip() != "0":
        note += "; not pushed yet"
    note += " (pm backup)"
    if foreign_records(db, read_file(path)):
        note += f"\n{FOREIGN_RECORDS.format(rel)}"
    return note


def proc_state(row):
    import json
    fields = json.loads(row["fields"])
    pid, cmd = fields.get("pid", ""), fields.get("cmd", "")
    if not pid:
        # A shell handle can't be checked from here, and must not read as healthy after a restart.
        return "[unverified]"
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, OverflowError, ValueError):
        return f"[DEAD pid {pid}]"
    except PermissionError:
        return f"[pid {pid} belongs to another user]"
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as source:
            running = source.read().decode("utf-8", "replace").replace("\0", " ")
    except OSError:
        return f"[alive pid {pid}]"
    # PIDs restart low after a reboot, so a live one may be unrelated. The first word is skipped
    # because the interpreter is the part most likely to be spelled differently, or to match by chance.
    words = cmd.split()
    if words and not any(word in running for word in words[1:] or words):
        return f"[pid {pid} runs something else]"
    return f"[alive pid {pid}]"


def cmd_next(a, db):
    runnable, waiting = task_queue(db)
    for row, _ in runnable:
        prio = "" if row["prio"] is None else f" p{row['prio']}"
        print(clip(f"{row['ref']} [{row['status']}{prio}] {row['title']}{field_text(row, ('brief', 'next'))}", a.width))
    for row, unmet in waiting:
        print(clip(f"waits: {row['ref']} on {', '.join(unmet)}: {row['title']}", a.width))
    if not runnable and not waiting:
        print("[pm] no queued tasks")
    return 0


# ---------------------------------------------------------------- commands: change
def cmd_add(a, db):
    kind = resolve_kind(a.kind)
    if len(a.words) > 2:
        raise Fail(f"expected [REF] TITLE, got {len(a.words)} words; quote the title")
    prefix = KINDS[kind].prefix
    if len(a.words) == 2 and not KINDS[kind].named and not re.fullmatch(re.escape(prefix) + r"\d+", a.words[0], re.I):
        raise Fail(f"a {kind} takes one title, so quote it; an explicit ref would look like {prefix}123")
    ref = a.words[0] if len(a.words) == 2 or kind == "doc" else None
    title, rest = split_title(a.words[-1])
    body = text_arg(a.body)
    body = "\n".join(filter(None, (rest, body)))
    if not title:
        raise Fail("the title is empty")
    author = a.by or ""
    tags = " ".join(dict.fromkeys(parse_tags(a.tag)))
    fields = parse_fields(a.set)
    fields = {key: value for key, value in fields.items() if value != ""}
    write_txn(db)
    links = wanted_links(db, a)
    ref = add_item(db, kind, ref, title, body, a.status, tags, author, a.prio, fields, links)
    supersede_targets(db, ref, kind, links, author)
    db.execute("COMMIT")
    print(ref)
    return 0


def cmd_log(a, db):
    title, rest = split_title(" ".join(a.text))
    if not title:
        raise Fail("the log entry is empty")
    write_txn(db)
    links = [("about", canonical(db, ref)) for ref in parse_refs(a.about)]
    ref = add_item(db, "log", None, title, rest, tags=" ".join(parse_tags(a.tag)), author=a.by or "", links=links)
    db.execute("COMMIT")
    print(ref)
    return 0


def cmd_set(a, db):
    import json
    # Before taking the write lock: a slow heredoc must not stall every other agent's writes.
    body = text_arg(a.body)
    appended = text_arg(a.append)
    write_txn(db)
    row = get_item(db, a.ref)
    kind = row["kind"]
    changes = {}
    if a.title is not None:
        changes["title"] = " ".join(a.title.split("\n"))
    if body is not None:
        changes["body"] = body
    if appended:
        addition = f"[{now()}] {appended}"
        base = changes.get("body", row["body"])
        changes["body"] = f"{base}\n\n{addition}" if base else addition
    if kind in APPEND_ONLY and {"title", "body"} & set(changes) and not a.force:
        hint = "add a new decision with --supersedes or --amends" if kind == "decision" else "add a new entry"
        raise Fail(f"{row['ref']} is append-only: {hint} (--force corrects a typo; the old text stays in --history)")
    if a.status:
        check_status(kind, a.status)
        changes["status"] = a.status
    if a.prio is not None:
        changes["prio"] = a.prio
    if a.tag or a.untag:
        tags = row["tags"].split()
        tags = [tag for tag in tags if tag not in parse_tags(a.untag)]
        changes["tags"] = " ".join(dict.fromkeys(tags + parse_tags(a.tag)))
    if a.set:
        fields = json.loads(row["fields"])
        for key, value in parse_fields(a.set).items():
            if value == "":
                fields.pop(key, None)
            else:
                fields[key] = value
        changes["fields"] = json.dumps(fields, ensure_ascii=False)
    links = wanted_links(db, a)
    unlink = []
    for spec in a.unlink or ():
        rel, sep, dst = spec.partition(":")
        if not sep or rel not in RELATIONS:
            raise Fail(f"--unlink expects REL:REF with REL one of {', '.join(RELATIONS)}")
        unlink.append((rel, dst))
    if not changes and not links and not unlink:
        raise Fail("nothing to change")
    author = a.by or ""
    changed = update_item(db, row["ref"], author=author, links_add=links, links_del=unlink, **changes)
    supersede_targets(db, row["ref"], kind, links, author)
    db.execute("COMMIT")
    print(row["ref"])
    if not changed:
        print("[pm] already that way; nothing recorded", file=sys.stderr)
    return 0


def cmd_import(a, db):
    """One atomic import: a duplicate or bad heading leaves the store untouched."""
    kind = resolve_kind(a.kind)
    try:
        with open(a.file, "rb") as source:
            text = normalize(source.read().decode("utf-8", "replace"))
    except OSError as exc:
        raise Fail(f"cannot read {a.file}: {exc.strerror}") from None
    try:
        heading = re.compile(a.split, re.M)
    except re.error as exc:
        raise Fail(f"bad --split pattern: {exc}") from None
    found = list(heading.finditer(text))
    if not found:
        raise Fail("--split matched nothing; nothing imported")
    tags = " ".join(parse_tags(a.tag))
    author = a.by or ""
    saved = None
    if not a.dry_run:
        # Records are never deleted and a re-run duplicates what has no ref, so this is the undo.
        saved = default_backup_path()
        write_backup(db, saved)
    write_txn(db)
    made = []
    outside = 0
    for index, match in enumerate(found):
        groups = match.groupdict()
        end = found[index + 1].start() if index + 1 < len(found) else len(text)
        # The body starts after the last captured group, so text the pattern matched but did not capture
        # is kept, unless it is only closing markup such as a table row's " |".
        start = match.end()
        if groups.get("title"):
            last = max(match.end(name) for name, value in groups.items() if value)
            if any(character.isalnum() for character in text[last:start]):
                start = last
            outside += max(0, start - match.start() - sum(len(value) for value in groups.values() if value))
        title = (groups.get("title") or match[0]).strip()
        fields = {key[2:]: value.strip() for key, value in groups.items() if key.startswith("f_") and value and value.strip()}
        stamp = full_stamp(groups["date"]) if groups.get("date") else None
        made.append(add_item(db, kind, groups.get("ref"), title, text[start:end].strip("\n"), a.status, tags, author,
                             fields=fields, stamp=stamp))
    if a.dry_run:
        db.execute("ROLLBACK")
    else:
        db.execute("COMMIT")
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'fts'").fetchone():
            db.execute("INSERT INTO fts(fts) VALUES ('optimize')")
    verb = "would import" if a.dry_run else "imported"
    print(f"[pm] {verb} {len(made)} {kind} records ({made[0]} … {made[-1]})")
    print(f"[pm] left out: {found[0].start()} characters before the first heading, {outside} heading characters outside named groups")
    if saved:
        print(f"[pm] snapshot before the import: {saved} (pm restore PATH undoes it)")
    return 0


# ---------------------------------------------------------------- commands: read
def filters(a, kinds=None):
    where, args = [], []
    if kinds:
        where.append("kind IN (%s)" % ",".join("?" * len(kinds)))
        args += kinds
    statuses = parse_refs(a.status) if getattr(a, "status", None) else None
    if statuses:
        for status in statuses:
            if status not in ALL_STATUSES:
                raise Fail(f"unknown status {status!r}; statuses: {' '.join(ALL_STATUSES)}")
        where.append("status IN (%s)" % ",".join("?" * len(statuses)))
        args += statuses
    for tag in parse_tags(getattr(a, "tag", None)):
        where.append("instr(' ' || tags || ' ', ?) > 0")
        args.append(f" {tag} ")
    if getattr(a, "by", None):
        where.append("author = ? COLLATE NOCASE")
        args.append(a.by)
    for ref in parse_refs(getattr(a, "about", None)):
        where.append("ref IN (SELECT src FROM links WHERE rel = 'about' AND dst = ?)")
        args.append(ref)
    if getattr(a, "since", None):
        where.append("updated >= ?")
        args.append(when(a.since))
    if getattr(a, "until", None):
        where.append("updated < ?")
        args.append(when(a.until))
    return where, args


def sort_records(records, key, descending):
    """Numbers in order, then text, then records without the value, in both directions: "the top
    few" must not be blanks, and a diverged run's nan would otherwise break the order around it."""
    import math
    numbers, texts, missing = [], [], []
    for record in records:
        value = record["fields"].get(key, record.get(key))
        if value in (None, ""):
            missing.append(record)
            continue
        try:
            amount = float(value)
        except (TypeError, ValueError):
            amount = math.nan
        (numbers if math.isfinite(amount) else texts).append((amount if math.isfinite(amount) else str(value), record))
    first = lambda pair: pair[0]
    ordered = sorted(numbers, key=first, reverse=descending) + sorted(texts, key=first, reverse=descending)
    return [record for _, record in ordered] + missing


def cmd_ls(a, db):
    import json
    kinds = [resolve_kind(a.kind)] if a.kind else None
    where, args = filters(a, kinds)
    if not a.all and not a.status:
        where.append("live = 1")
    if not kinds and not a.about:
        # A bare listing would otherwise be mostly journal lines.
        where.append("kind != 'log'")
    order = "prio IS NULL, prio, id" if kinds == ["task"] else "id DESC"
    sql = "SELECT ref, kind, status, title, tags, author, prio, fields, created, updated FROM items"
    rows = db.execute(f"{sql} {'WHERE ' + ' AND '.join(where) if where else ''} ORDER BY {order}", args).fetchall()
    records = [dict(row, fields=json.loads(row["fields"])) for row in rows]
    if a.sort:
        records = sort_records(records, a.sort, a.desc)
    # A tool reading --json can't see the truncation notice, so only an explicit limit applies there.
    limit = a.limit if a.limit is not None else (0 if a.json else 50)
    shown = records[:limit] if limit else records
    if a.json:
        print(json.dumps(shown, ensure_ascii=False, indent=1))
        return 0
    columns = [name for name in (a.fields or "").split(",") if name]
    for rec in shown:
        extras = "".join(f" {name}={rec['fields'].get(name, rec.get(name, ''))}" for name in columns)
        kind = "" if kinds else f"{rec['kind']:9s}"
        status = "" if rec["status"] == KINDS[rec["kind"]].quiet else f"[{rec['status']}] "
        print(clip(f"{rec['ref']:10s} {kind}{rec['updated'][5:16]}Z {status}{rec['title']}{extras}", a.width))
    if not records:
        print("[pm] no records; --all includes closed ones" if not a.all else "[pm] no records")
    elif len(records) > len(shown):
        print(f"[pm] {len(shown)} of {len(records)} shown; --limit 0 lists all", file=sys.stderr)
    return 0


def parse_range(text, count):
    match = re.fullmatch(r"(\d+)?(-)?(\d+)?", text or "")
    if not match or not (match[1] or match[3]):
        raise Fail(f"--lines expects A-B, A- or A, got {text!r}")
    start = int(match[1] or 1)
    end = int(match[3]) if match[3] else (count if match[2] else start)
    if not 1 <= start <= min(end, count):
        raise Fail(f"this record has {count} body lines; --lines {text} selects none")
    return start, end


def print_bounded(lines, ref, first=1, numbered=False, full=False):
    """A record can be hundreds of KB, the context cost this tool exists to remove, so stop at a limit
    and say how to continue."""
    used = 0
    for offset, line in enumerate(lines):
        lineno = first + offset
        if not full and (offset >= SHOW_LINES or used + len(line) > SHOW_CHARS):
            if offset == 0:
                print(line[:SHOW_CHARS])
                print(f"[pm] line {lineno} clipped at {SHOW_CHARS} characters; use --full", file=sys.stderr)
            else:
                print(f"[pm] stopped before line {lineno} (limit {SHOW_LINES} lines or {SHOW_CHARS} characters). "
                      f"Continue: pm show {ref} --lines {lineno}- ; or --full", file=sys.stderr)
            return
        used += len(line) + 1
        print(f"{lineno}:{line}" if numbered else line)


def cmd_show(a, db):
    import json
    row = get_item(db, a.ref)
    ref = row["ref"]
    if a.history or a.rev is not None:
        return show_history(db, ref, a)
    links = out_links(db, ref)
    back = db.execute("SELECT l.rel, l.src, i.kind, i.status, i.title FROM links l LEFT JOIN items i ON i.ref = l.src "
                      "WHERE l.dst = ? ORDER BY i.id DESC", (ref,)).fetchall()
    if a.json:
        print(json.dumps({**dict(row), "fields": json.loads(row["fields"]), "links": links,
                          "backlinks": [dict(item) for item in back]}, ensure_ascii=False, indent=1))
        return 0
    lines = row["body"].split("\n") if row["body"] else []
    if a.lines:
        start, end = parse_range(a.lines, len(lines))
        print_bounded(lines[start - 1:end], ref, start, True, a.full)
        return 0
    head = f"{ref} {row['kind']} [{row['status']}]"
    if row["author"]:
        head += f" by {row['author']}"
    print(f"{head}  created {row['created']}  updated {row['updated']}")
    print(row["title"])
    if row["tags"]:
        print(f"tags: {row['tags']}")
    if row["prio"] is not None:
        print(f"prio: {row['prio']}")
    for key, value in json.loads(row["fields"]).items():
        print(f"{key}: {value}")
    for rel, dst in links:
        print(f"{rel}: {dst}")
    related = []
    for item in back:
        if item["rel"] == "about":
            related.append(item)
        else:
            print(f"{RELATION_INVERSE.get(item['rel'], item['rel'])}: {item['src']}")
    if lines:
        print()
        print_bounded(lines, ref, 1, a.number, a.full)
    if related:
        print("\nabout this record:")
        for item in related[:20]:
            print(clip(f"  {item['src']} {item['kind']} [{item['status']}] {item['title']}", a.width))
        if len(related) > 20:
            print(f"  … {len(related) - 20} more (pm ls --all --about {ref})")
    return 0


def show_history(db, ref, a):
    import json
    import zlib
    rows = db.execute("SELECT id, at, author, snapshot FROM revisions WHERE ref = ? ORDER BY id", (ref,)).fetchall()
    if a.rev is not None:
        if not 1 <= a.rev <= len(rows):
            raise Fail(f"{ref} has revisions 1..{len(rows)}")
        old = json.loads(zlib.decompress(rows[a.rev - 1]["snapshot"]))
        print(f"{ref} before revision {a.rev} [{old['status']}] {old['title']}")
        print_bounded(old["body"].split("\n"), ref, 1, False, a.full)
        return 0
    current = get_item(db, ref)
    states = [json.loads(zlib.decompress(row["snapshot"])) for row in rows]
    following = states[1:] + [dict(current)]
    for index, (row, old, new) in enumerate(zip(rows, states, following), 1):
        changed = [key for key in ("title", "body", "status", "tags", "prio", "fields") if old[key] != new[key]]
        by = f" by {row['author']}" if row["author"] else ""
        print(f"{index} {row['at']}{by} changed {', '.join(changed) or 'links'}")
    if not rows:
        print(f"[pm] {ref} has not changed since it was created")
    return 0


def cmd_export(a, db):
    import json
    kinds = [resolve_kind(kind) for kind in parse_refs(a.kind)] if a.kind else None
    where, args = filters(a, kinds)
    rows = db.execute(f"SELECT * FROM items {'WHERE ' + ' AND '.join(where) if where else ''} ORDER BY kind, id", args).fetchall()
    if a.out:
        if os.path.exists(a.out):
            raise Fail(f"{a.out} exists; choose another path")
        warn_if_in_repo(a.out)
    sink = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    current = None
    for row in rows:
        links = out_links(db, row["ref"])
        if a.format == "jsonl":
            record = {key: row[key] for key in row.keys() if key not in ("id", "extra", "live")}
            record.update(fields=json.loads(row["fields"]), links=links)
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            continue
        if row["kind"] != current:
            current = row["kind"]
            sink.write(f"# {current}\n\n")
        sink.write(f"## {row['ref']} — {row['title']}\n")
        meta = [f"status: {row['status']}", f"created: {row['created']}", f"updated: {row['updated']}"]
        meta += [f"by: {row['author']}"] if row["author"] else []
        meta += [f"tags: {row['tags']}"] if row["tags"] else []
        meta += [f"prio: {row['prio']}"] if row["prio"] is not None else []
        meta += [f"{key}: {value}" for key, value in json.loads(row["fields"]).items()]
        meta += [f"{rel}: {dst}" for rel, dst in links]
        sink.write("".join(f"- {line}\n" for line in meta))
        sink.write(f"\n{row['body']}\n\n" if row["body"] else "\n")
    if a.out:
        sink.close()
        print(f"[pm] wrote {len(rows)} records to {a.out}")
    return 0


def backup_dir():
    return os.path.join(os.path.dirname(os.path.abspath(store_path())), "backups")


def default_backup_path():
    name = os.path.splitext(os.path.basename(store_path()))[0]
    base = os.path.join(backup_dir(), f"{name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    path, attempt = base + ".db", 1
    while os.path.exists(path):
        attempt += 1
        path = f"{base}-{attempt}.db"
    return path


def write_backup(db, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), mode=0o700, exist_ok=True)
    target = sqlite3.connect(path)
    with target:
        db.backup(target)
    target.close()


def flip_bytes(data):
    # Newlines stay: a chance hit from a non-ASCII search with a text flag then prints rows, not the whole file.
    return data.translate(bytes(value if value == 0x0a else value ^ 0x80 for value in range(256)))


def encode_records(db):
    """The rows as the bytes committed to the repository: ASCII JSON with each byte's top bit flipped,
    after one NUL. An ASCII search has nothing to match and the NUL marks the file as binary for grep,
    ripgrep and Git. Hex is one long line of text, so searching for `2026` would print all of it.
    Compression gives Git nothing to delta: 40 snapshots of 2.7 MB of text took 21.5 MB, against 1.9 MB.
    One line per row in a fixed order, so the same records give the same bytes and an unchanged record
    stays byte-identical between commits."""
    import json
    lines = []
    db.execute("BEGIN")  # One view across the tables, so a concurrent writer cannot split a change.
    try:
        for table, order in RECORD_TABLES.items():
            for row in db.execute(f"SELECT * FROM {table} ORDER BY {order}"):
                lines.append(json.dumps([table, *(value.hex() if isinstance(value, bytes) else value for value in row)]))
    finally:
        db.execute("COMMIT")
    header = json.dumps({"pm_records": RECORDS_FORMAT, "schema": SCHEMA_VERSION, "rows": len(lines)})
    return b"\0" + flip_bytes("\n".join([header, *lines, ""]).encode("ascii"))


def decode_records(data, source):
    import json
    try:
        header, *lines = flip_bytes(data[1:]).decode("ascii").split("\n")
        header = json.loads(header)
        # The count and final newline catch a file cut short, even exactly on a line boundary.
        whole = data[:1] == b"\0" and header["pm_records"] == RECORDS_FORMAT and lines.pop() == "" and header["rows"] == len(lines)
    except (ValueError, KeyError, TypeError, IndexError):
        whole = False
    if not whole:
        raise Fail(f"{source} is not a complete pm records file; nothing changed")
    if header["schema"] != SCHEMA_VERSION:
        raise Fail(f"{source} has schema {header['schema']}; this pm expects {SCHEMA_VERSION}. Nothing changed")
    return lines


def records_mark(data):
    # PRAGMA application_id holds a signed 32-bit integer, kept positive so it reads back unchanged.
    import zlib
    return zlib.crc32(data) & 0x7fffffff


def foreign_records(db, data):
    """The committed file is not what this store last wrote, so another clone or a branch wrote it."""
    return data is not None and records_mark(data) != db.execute("PRAGMA application_id").fetchone()[0]


FOREIGN_RECORDS = ("{} is not what this store last committed, so it came from another clone or branch. "
                   "`pm restore` takes those records; `pm backup --force` replaces them with this store's.")


def load_records(path, data, source):
    import json
    lines = decode_records(data, source)
    db = create_store(path)
    write_txn(db)
    for table in RECORD_TABLES:
        db.execute(f"DELETE FROM {table}")  # create_store's seed plan
    try:
        for line in lines:
            table, *row = json.loads(line)
            if table not in RECORD_TABLES:
                raise ValueError(table)
            if table == "revisions":
                row[4] = bytes.fromhex(row[4])
            db.execute(f"INSERT INTO {table} VALUES ({', '.join('?' * len(row))})", row)
    except (ValueError, TypeError, IndexError, sqlite3.Error):
        raise Fail(f"{source} is not a complete pm records file; nothing changed") from None
    db.execute(f"PRAGMA application_id={records_mark(data)}")
    db.execute("COMMIT")
    return db


def read_file(path):
    try:
        with open(path, "rb") as source:
            return source.read()
    except FileNotFoundError:
        return None


def write_file(path, data):
    with open(path + ".tmp", "wb") as sink:
        sink.write(data)
    os.replace(path + ".tmp", path)


def restore_store(path, source):
    """Replace the store with SOURCE, a records file or a copy of a store, and return where the old
    store was kept. Building beside it first means a bad source leaves the store untouched."""
    data = read_file(source)
    if data is None:
        raise Fail(f"{source} does not exist; nothing changed")
    temp = path + ".restoring"
    if os.path.exists(temp):
        os.remove(temp)
    os.makedirs(os.path.dirname(os.path.abspath(path)), mode=0o700, exist_ok=True)
    kept = None
    try:
        if data.startswith(b"SQLite format 3\0"):
            origin = open_valid(source)
            write_backup(origin, temp)
            origin.close()
        else:
            load_records(temp, data, source).close()
        if os.path.exists(path):
            kept = default_backup_path()
            try:
                write_backup(connect(path), kept)
            except sqlite3.OperationalError:
                raise  # Busy or read-only, which says nothing about the store's health.
            except sqlite3.DatabaseError:
                os.replace(path, kept)  # Too damaged to read, which may be why it is being replaced.
        # A leftover journal would be replayed into the new file.
        if os.path.exists(path + "-journal"):
            os.remove(path + "-journal")
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    return kept


def commit_records(common, root, path, data):
    """Commit DATA as the records file and return the branch, or None if it was already committed.
    A failed commit puts the file back: tools/wt.sh refuses a dirty main checkout."""
    import fcntl
    import subprocess
    rel = os.path.relpath(path, root)

    def git(*args):
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)

    branch = git("symbolic-ref", "-q", "--short", "HEAD")
    if branch.returncode:
        raise Fail(f"{root} has no branch checked out; check one out and run pm backup again. Nothing changed")
    with open(os.path.join(common, "agent-base.merge.lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # tools/wt.sh merge holds this while validating, and aborts if main moves under it.
            raise Fail("a merge is validating; run pm backup again when it finishes. Nothing changed") from None
        previous = read_file(path)
        write_file(path, data)
        added = git("add", "--", rel)
        if not added.returncode and not git("diff", "--cached", "--quiet", "--", rel).returncode:
            return None
        done = added if added.returncode else git("commit", "-q", "--only", "-m", "Snapshot project records", "--", rel)
        if done.returncode:
            git("reset", "-q", "--", rel)
            if previous is None:
                os.remove(path)
            else:
                write_file(path, previous)
            raise Fail(f"could not commit {rel}, so nothing changed: {(done.stderr or done.stdout).strip()}")
    return branch.stdout.strip()


def cmd_backup(a, db):
    if a.path:
        if os.path.exists(a.path):
            raise Fail(f"{a.path} exists; choose another path")
        warn_if_in_repo(a.path)
        write_backup(db, a.path)
        print(f"[pm] backup: {a.path}")
        return 0
    if os.environ.get("PM_DB"):
        raise Fail("PM_DB is set, so this store has no owning repository; give pm backup a PATH")
    top, common = require_repo()
    root, path = records_location(top, common, covering_scope(top, read_pointers(common)))
    data = encode_records(db)
    previous = read_file(path)
    rel = os.path.relpath(path, root)
    if previous != data and foreign_records(db, previous) and not a.force:
        raise Fail(FOREIGN_RECORDS.format(rel))
    branch = commit_records(common, root, path, data)
    write_txn(db)
    db.execute(f"PRAGMA application_id={records_mark(data)}")
    db.execute("COMMIT")
    if branch:
        print(f"[pm] committed {rel} on {branch} ({len(data) / 1e6:.1f} MB); it leaves this disk with your next push")
    else:
        print(f"[pm] {rel} already holds these records; nothing to commit")
    return 0


def cmd_restore(a):
    path = store_path()
    if a.file:
        source = a.file
    elif os.environ.get("PM_DB"):
        raise Fail("PM_DB is set, so this store has no committed records; give pm restore a FILE")
    else:
        source = current_records()[1]
    kept = restore_store(path, source)
    print(f"[pm] restored {path} from {source}")
    if kept:
        print(f"[pm] the previous store is kept at {kept} (pm restore PATH puts it back)")
    return 0


# ---------------------------------------------------------------- grep
def regex_parser():
    try:
        from re import _parser  # Python 3.11+
        return _parser
    except ImportError:
        import sre_parse
        return sre_parse


def required_literals(parsed):
    """Literal strings every match must contain, as AND-of-OR clauses, for the trigram prefilter.

    It may leave out anything: the regex still decides on the candidates, so a weak clause only costs
    speed. It must never demand a literal a match can lack, because the index would then hide a real
    hit. So only mandatory paths count: repeats need min >= 1, a branch needs a clause in every
    alternative, and lookaround, group references and conditionals contribute nothing."""
    clauses, run = [], []

    def flush():
        if len(run) >= 3:
            clauses.append(["".join(run)])
        run.clear()

    for op, arg in parsed:
        name = getattr(op, "name", str(op))
        if name == "LITERAL":
            run.append(chr(arg))
            continue
        flush()
        if name == "SUBPATTERN":
            clauses += required_literals(arg[3])
        elif name == "ATOMIC_GROUP":
            clauses += required_literals(arg)
        elif name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT") and arg[0] >= 1:
            clauses += required_literals(arg[2])
        elif name == "BRANCH":
            alternatives = [required_literals(branch) for branch in arg[1]]
            if all(alternatives):
                clause = []
                for alternative in alternatives:
                    clause += max(alternative, key=lambda option: min(len(text) for text in option))
                clauses.append(clause)
    flush()
    return clauses


def index_query(source, flags):
    """An FTS5 MATCH string for the pattern, or None when the regex offers nothing to search on.

    The index folds case and the regex then re-checks, so candidates are a superset, with two limits
    under -i. Python equates many non-ASCII letters that SQLite does not (Georgian, Cherokee and more),
    so non-ASCII literals are dropped and the search widens or scans. And Python also equates ASCII i
    with Turkish İ and ı, which SQLite does not, nor do grep and ripgrep: text with those letters is
    only an -i match for an ASCII i when scanning. Every other ASCII letter agrees."""
    try:
        clauses = required_literals(regex_parser().parse(source, flags))
    except Exception:  # A private API: a change there must cost speed, never results.
        return None
    # "(?" also covers scoped flags such as (?i:...), which the compiled flags don't show.
    if flags & re.I or "(?" in source:
        clauses = [clause for clause in clauses if all(text.isascii() for text in clause)]
    if not clauses:
        return None
    clauses.sort(key=lambda clause: -min(len(text) for text in clause))
    quoted = ("(" + " OR ".join('"' + text.replace('"', '""') + '"' for text in clause) + ")" for clause in clauses[:6])
    return " AND ".join(quoted)


def fit(line, match, width):
    """Clip around the match: these records hold very long lines, and context is the budget."""
    if not width or len(line) <= width:
        return line
    start = max(0, match.start() - width // 3) if match else 0
    end = start + width
    return ("…" if start else "") + line[start:end] + ("…" if end < len(line) else "")


def refuse_other_dialects(text):
    """Python reads these as something else, so a grep habit would become a false "no match"."""
    if re.search(r"\[\[?:\w+:\]", text):
        raise Fail(rf"{text!r} is a POSIX class, which Python regex misreads; use \d, \s, \w or [a-z]")
    if re.search(r"(?<!\\)(?:\\\\)*\\[<>]", text):
        raise Fail(r"\< and \> are not word boundaries here; use \b, or plain < and > for the characters")


def set_alarm(seconds):
    import signal
    if hasattr(signal, "SIGALRM"):
        def expired(signum, frame):
            raise Fail(f"search stopped after {seconds} s: Python's regex engine backtracks badly on long lines. "
                       "Use -F or fewer .* and nested repeats, narrow with -k/--since/--tag, or raise --timeout.")
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(seconds)


def cmd_grep(a, db):
    set_alarm(a.timeout)
    try:
        return search(a, db)
    finally:
        set_alarm(0)


def search(a, db):
    patterns = list(a.regexp or [])
    if a.pattern is not None:
        patterns.insert(0, a.pattern)
    if not patterns:
        raise Fail("no pattern; usage: pm grep PATTERN [flags]")
    if not a.fixed_strings:
        for text in patterns:
            refuse_other_dialects(text)
    parts = [re.escape(text) if a.fixed_strings else text for text in patterns]
    source = "|".join(f"(?:{text})" for text in parts) if len(parts) > 1 else parts[0]
    if a.word_regexp:
        # Not \b: it needs a word character inside the match, so "C++" or "D018:" could never match.
        source = rf"(?<!\w)(?:{source})(?!\w)"
    if a.line_regexp:
        source = rf"^(?:{source})$"
    flags = re.I if a.ignore_case else 0
    try:
        regex = re.compile(source, flags)
    except (re.error, RecursionError, OverflowError) as exc:
        raise Fail(f"bad pattern: {exc}") from None

    kinds = [resolve_kind(kind) for kind in parse_refs(a.kind)] if a.kind else None
    where, args = filters(a, kinds)
    if a.live:
        where.append("live = 1")
    select = "SELECT ref, kind, status, created, title, body, extra FROM items"
    tail = " ORDER BY id DESC"
    match_query = None if a.invert_match or a.no_index else index_query(source, regex.flags)
    rows = None
    if match_query:
        try:
            clause = " AND ".join(["id IN (SELECT rowid FROM fts WHERE fts MATCH ?)"] + where)
            # fetchall: an open cursor holds the read lock, and a slow regex or a stalled pipe would
            # then block every writer until its busy timeout.
            rows = db.execute(f"{select} WHERE {clause}{tail}", [match_query] + args).fetchall()
        except (sqlite3.Error, UnicodeError):
            rows = None  # No index in this store, or a query FTS5 rejects: fall back to scanning.
    if rows is None:
        rows = db.execute(f"{select}{' WHERE ' + ' AND '.join(where) if where else ''}{tail}", args).fetchall()

    search = regex.search
    invert = a.invert_match
    before = a.before_context if a.before_context is not None else a.context
    after = a.after_context if a.after_context is not None else a.context
    if a.only_matching:
        before = after = 0
    write = sys.stdout.write
    budget = a.max_lines or sys.maxsize
    printed = lines_hit = records_hit = 0
    capped = group_printed = False

    def emit(label, place, line, sep=":"):
        nonlocal printed, capped
        if printed >= budget:
            capped = True
        elif a.only_matching and sep == ":" and not invert:
            for found in regex.finditer(line):
                if found.group():
                    if printed >= budget:
                        capped = True
                        return
                    write(f"{label}:{place}:{found.group()}\n")
                    printed += 1
        else:
            write(f"{label}{sep}{place}{sep}{fit(line, search(line), a.width)}\n")
            printed += 1

    for row in rows:
        kind, title, body, extra = row[1], row[4], row[5], row[6]
        body_lines = body.split("\n") if body else ()
        hits = [index for index, line in enumerate(body_lines) if (search(line) is None) == invert]
        title_hit = (search(title) is None) == invert
        extra_hits = []
        for line in extra.split("\n"):
            key, _, value = line.partition(": ")
            if (search(value) is None) == invert:
                extra_hits.append((key, value))
        if a.max_count:
            hits = hits[:max(0, a.max_count - title_hit)]
            extra_hits = extra_hits[:max(0, a.max_count - title_hit - len(hits))]
        count = len(hits) + title_hit + len(extra_hits)
        if not count:
            continue
        records_hit += 1
        lines_hit += count
        if a.files_with_matches or a.count:
            if printed >= budget:
                capped = True
            else:
                write(f"{row[0]}:{count}\n" if a.count else f"{row[0]}\n")
                printed += 1
            continue
        if printed >= budget:
            capped = True
            continue

        status = row[2]
        if kind == "log":
            label = f"{row[0]}[{row[3][:16]}Z]"
        elif status == KINDS[kind].quiet:
            label = row[0]
        else:
            label = f"{row[0]}[{status}]"

        if title_hit:
            emit(label, "title", title)
        if hits and (before or after):
            wanted = sorted({near for hit in hits
                             for near in range(max(0, hit - before), min(len(body_lines), hit + after + 1))})
            hit_set = set(hits)
            previous = None
            for index in wanted:
                if group_printed and (previous is None or index != previous + 1) and printed < budget:
                    write("--\n")
                    printed += 1
                emit(label, index + 1, body_lines[index], ":" if index in hit_set else "-")
                group_printed = True
                previous = index
        else:
            for index in hits:
                emit(label, index + 1, body_lines[index])
        for key, value in extra_hits:
            emit(label, key, value)

    if capped:
        print(f"[pm] output capped at {a.max_lines} lines; {lines_hit} matching lines in {records_hit} records. "
              "Narrow the search (-k, --live, --since, --tag) or raise --max-lines (0 = no cap).", file=sys.stderr)
    if not lines_hit and not a.fixed_strings and r"\|" in source:
        print(r"[pm] note: \| is a literal pipe here, as in rg; write | for alternation.", file=sys.stderr)
    return 0 if lines_hit else 1


# ---------------------------------------------------------------- argument parsing
def common_links(parser):
    parser.add_argument("--after", action="append", metavar="REF", help="task must wait for REF (comma-separated)")
    parser.add_argument("--about", action="append", metavar="REF", help="this record concerns REF")
    parser.add_argument("--supersedes", action="append", metavar="REF", help="marks that decision superseded")
    parser.add_argument("--amends", action="append", metavar="REF", help="links without changing its status")


def filter_args(parser):
    parser.add_argument("--status", action="append", help="comma-separated")
    parser.add_argument("--tag", action="append")
    parser.add_argument("--by")
    parser.add_argument("--about", action="append", metavar="REF")
    parser.add_argument("--since", help="last changed at or after: 7d, 6h, 30m or an ISO date")
    parser.add_argument("--until", help="last changed before")


def args_init(p):
    p.add_argument("--subdir", action="store_true", help="a store for this directory only, for one project in a larger repository")
    p.add_argument("--attach", metavar="NAME", help="point this directory at an existing store")
    p.add_argument("--force", action="store_true", help="let --attach replace the store this directory already uses")


def args_add(p):
    p.add_argument("kind", help=" ".join(KINDS))
    p.add_argument("words", nargs="+", metavar="[REF] TITLE")
    p.add_argument("--body", help="text, - for stdin, @path for a file")
    p.add_argument("--status")
    p.add_argument("--tag", action="append")
    p.add_argument("--by", help="who decided or wrote this, e.g. user")
    p.add_argument("--prio", type=int, help="lower runs sooner")
    p.add_argument("-s", "--set", action="append", metavar="KEY=VALUE", help="any field: owner, where, brief, next, result, val, verdict …")
    common_links(p)


def args_log(p):
    p.add_argument("text", nargs="+")
    p.add_argument("--about", action="append", metavar="REF")
    p.add_argument("--tag", action="append")
    p.add_argument("--by")


def args_set(p):
    p.add_argument("ref")
    p.add_argument("--title")
    p.add_argument("--body", help="replace the body: text, - for stdin, @path")
    p.add_argument("--append", help="add a stamped paragraph")
    p.add_argument("--status")
    p.add_argument("--tag", action="append")
    p.add_argument("--untag", action="append")
    p.add_argument("--by")
    p.add_argument("--prio", type=int)
    p.add_argument("-s", "--set", action="append", metavar="KEY=VALUE", help="KEY= removes the field")
    p.add_argument("--unlink", action="append", metavar="REL:REF")
    p.add_argument("--force", action="store_true", help="edit an append-only record's text (typos)")
    common_links(p)


def args_show(p):
    p.add_argument("ref")
    p.add_argument("-n", "--number", action="store_true", help="number body lines")
    p.add_argument("--lines", metavar="A-B", help="print only these body lines")
    p.add_argument("--full", action="store_true", help="no output limit")
    p.add_argument("--history", action="store_true")
    p.add_argument("--rev", type=int, help="the text as it was before revision N")
    p.add_argument("--json", action="store_true")
    p.add_argument("--width", type=int, default=200)


def args_ls(p):
    p.add_argument("kind", nargs="?")
    p.add_argument("--all", action="store_true", help="include closed records")
    filter_args(p)
    p.add_argument("--limit", type=int, help="default 50, or all with --json; 0 = no limit")
    p.add_argument("--fields", help="comma-separated columns to add")
    p.add_argument("--sort", metavar="NAME", help="sort by a column or field, numerically where possible")
    p.add_argument("--desc", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--width", type=int, default=200, help="clip rows; 0 = no clipping")


def args_next(p):
    p.add_argument("--width", type=int, default=200)


def args_resume(p):
    p.add_argument("--logs", type=int, default=12)
    p.add_argument("--queue", type=int, default=10)
    p.add_argument("--width", type=int, default=240)


def args_grep(p):
    import argparse
    p.add_argument("pattern", nargs="?")
    p.add_argument("-e", "--regexp", action="append", metavar="PATTERN", help="repeatable")
    p.add_argument("-i", "--ignore-case", action="store_true")
    p.add_argument("-w", "--word-regexp", action="store_true")
    p.add_argument("-x", "--line-regexp", action="store_true")
    p.add_argument("-F", "--fixed-strings", action="store_true")
    p.add_argument("-v", "--invert-match", action="store_true")
    p.add_argument("-o", "--only-matching", action="store_true")
    p.add_argument("-c", "--count", action="store_true", help="REF:count per record")
    p.add_argument("-l", "--files-with-matches", action="store_true", help="refs only")
    p.add_argument("-A", "--after-context", type=int, metavar="N")
    p.add_argument("-B", "--before-context", type=int, metavar="N")
    p.add_argument("-C", "--context", type=int, default=0, metavar="N")
    p.add_argument("-m", "--max-count", type=int, metavar="N", help="per record")
    # Muscle memory from grep and rg; each already holds here.
    for flag in ("-n", "-E", "-H", "-P", "-r"):
        p.add_argument(flag, action="store_true", help=argparse.SUPPRESS)
    p.add_argument("-k", "--kind", action="append", help="comma-separated kinds")
    p.add_argument("--live", action="store_true", help="skip closed records (superseded, done, retired …)")
    filter_args(p)
    p.add_argument("--max-lines", type=int, default=200, help="output cap; 0 = none")
    p.add_argument("--timeout", type=int, default=10, metavar="SECONDS", help="stop a slow regex; 0 = no limit")
    p.add_argument("--width", type=int, default=400, help="clip long lines around the match; 0 = none")
    p.add_argument("--no-index", action="store_true", help=argparse.SUPPRESS)


def args_export(p):
    p.add_argument("--format", choices=("md", "jsonl"), default="md")
    p.add_argument("--out", help="default stdout; a file inside a repository is searchable, unlike the store")
    p.add_argument("-k", "--kind", action="append")
    filter_args(p)


def args_backup(p):
    p.add_argument("path", nargs="?", help="copy the store here instead of committing it")
    p.add_argument("--force", action="store_true", help="replace committed records that came from another clone or branch")


def args_restore(p):
    p.add_argument("file", nargs="?", help="a records file or a copy of a store; default: this project's committed records")


def args_import(p):
    p.add_argument("file")
    p.add_argument("--kind", required=True)
    p.add_argument("--split", required=True, help="heading regex; named groups ref and title are used if present")
    p.add_argument("--status")
    p.add_argument("--tag", action="append")
    p.add_argument("--by")
    p.add_argument("--dry-run", action="store_true")


# name: (handler, argument builder, needs an open store, help)
COMMANDS = {
    "brief": (cmd_brief, None, False, "print the command card for the orchestrator"),
    "init": (cmd_init, args_init, False, "create this repository's store"),
    "where": (cmd_where, None, True, "store location, size and counts"),
    "resume": (cmd_resume, args_resume, True, "everything needed to continue after a restart"),
    "grep": (cmd_grep, args_grep, True, "search all records, grep-style"),
    "ls": (cmd_ls, args_ls, True, "list records, one per line"),
    "show": (cmd_show, args_show, True, "one full record"),
    "next": (cmd_next, args_next, True, "runnable tasks, then blocked ones"),
    "add": (cmd_add, args_add, True, "new record"),
    "log": (cmd_log, args_log, True, "journal entry"),
    "set": (cmd_set, args_set, True, "change a record"),
    "import": (cmd_import, args_import, True, "split a Markdown file into records"),
    "export": (cmd_export, args_export, True, "dump records as Markdown or JSONL"),
    "backup": (cmd_backup, args_backup, True, "commit the records to this repository, or copy the store to a file"),
    "restore": (cmd_restore, args_restore, False, "replace the store with the committed records or a copy"),
}


def build_parser(wanted):
    import argparse
    parser = argparse.ArgumentParser(prog="pm", description="Project records for an orchestrating agent. Start with: pm brief")
    sub = parser.add_subparsers(dest="command", required=True)
    # Only the requested command's parser: each one costs gettext file lookups, and this runs per call.
    for name in COMMANDS if wanted is None else (wanted,):
        _, builder, _, help_text = COMMANDS[name]
        command = sub.add_parser(name, help=help_text, description=help_text)
        if builder:
            builder(command)
    return parser


def main(argv):
    wanted = argv[0] if argv and argv[0] in COMMANDS else None
    a = build_parser(wanted).parse_args(argv)
    handler, _, needs_store, _ = COMMANDS[a.command]
    if not needs_store:
        return handler(a)
    # The connection closes when this returns, which rolls back a refused write. A hot journal left
    # behind would stop a later read-only search, so keep no reference that outlives this call.
    return handler(a, open_store())


def run():
    # Agents' terminals vary; a stray non-ASCII byte must not turn into a crash after the work is done.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    # A shell's "$(tail build.log)" can hold invalid UTF-8, which SQLite would refuse.
    argv = [arg.encode("utf-8", "surrogateescape").decode("utf-8", "replace") for arg in sys.argv[1:]]
    try:
        code = main(argv)
        sys.stdout.flush()
    except Fail as exc:
        print(f"[pm] {exc}", file=sys.stderr)
        code = 2
    except BrokenPipeError:
        # `pm grep … | head` closing the pipe is success, not an error.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        code = 0
    except sqlite3.Error as exc:
        print(f"[pm] database error: {exc}", file=sys.stderr)
        code = 2
    except Exception as exc:  # A traceback's exit status 1 would read as "no match" to a grep caller.
        print(f"[pm] {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 2
    return code


if __name__ == "__main__":
    sys.exit(run())
