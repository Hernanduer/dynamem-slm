"""A changed file as a patch small enough to send to Colab through a notebook cell, checked before it is sent:

    python3 runs/diag/mkpatch.py OLD NEW PATCH

Writes PATCH: the `@@` headers and `+` lines of `diff -U0 OLD NEW` (the removed lines are not needed: the headers say
which lines go). Then applies it to OLD with `apply`, the same function the cell on Colab runs, and prints the md5 of the
result beside NEW's: they must be equal. On Colab: the patch goes up with %%writefile, the cell holds `apply` and prints
the md5 of what it wrote, which must be NEW's again."""
import hashlib
import re
import subprocess
import sys


def apply(old, patch):
    """old: the lines of the old file; patch: the text of a patch as written here. -> the lines of the new file."""
    hunks = []
    for line in patch.split("\n"):
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", line)
        if m:
            hunks.append((int(m[1]), 1 if m[2] is None else int(m[2]), []))
        elif line.startswith("+") and hunks:
            hunks[-1][2].append(line[1:])
    for at, n, new in reversed(hunks):  # from the end backwards, so the line numbers before a hunk stay the old file's
        start = at - 1 if n else at      # nothing removed: the new lines go after line `at`
        old[start:start + n] = new
    return old


def main():
    old, new, out = sys.argv[1:4]
    diff = subprocess.run(["diff", "-U0", old, new], capture_output=True, text=True).stdout
    keep = [l for l in diff.split("\n") if l.startswith("@@") or (l.startswith("+") and not l.startswith("+++ "))]
    patch = "\n".join(keep) + "\n"
    open(out, "w").write(patch)
    lines = open(old).read().split("\n")
    made = "\n".join(apply(lines, patch))
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
    print(f"{out}: {len(keep)} lines, {len(patch):,} bytes, {sum(l.startswith('@@') for l in keep)} hunks; applied to {old}: {md5(made)}; {new}: {md5(open(new).read())}; {'EQUAL' if made == open(new).read() else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
