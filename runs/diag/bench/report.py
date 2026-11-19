"""Grade the replies score.py kept and write the tables: build/bench/<name>.txt, <name>.samples.txt and summary.txt.
Standard library only (reads our own result files).

    python runs/diag/bench/report.py build/bench dh dp babi proofwriter stepgame boxes clutrr mctest

Strict: no tool call, not cut at the reply limit, and the reply equals an accepted answer after lower-casing and turning
punctuation into spaces. Lenient: no tool call, not cut, and an accepted answer stands in the reply as whole words; where the
item has labels or options, no other label's or option's phrase does (a phrase inside a longer matched one does not count:
"lower left" names lower-left, not left); boxes: the set of the scenario's objects named is the box's; MCTest wording B (no
options offered): the right option shares the most words with the reply, alone. Baseline: the share of the group's most
frequent gold answer among the scored items (majority class); chance where the answer is one of a fixed set.
Other columns: tokens (mean prompt tokens), spelt% (prompt words spelled letter by letter), drop (items over 1,000 tokens),
cut (prompts cut from the front: bAbI), calls (replies with a tool call), long (replies cut at the 64-token reply limit),
+cut (lenient, counting cut replies too)."""
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from text import has_words, norm  # noqa: E402

STOP = set("the a an to of and in on at is was were he she it they his her for with that this what who did do does be by from".split())


def ok(r, cut=False):
    return not r.get("dropped") and r.get("calls", 0) == 0 and (cut or not r.get("truncated"))


def strict(r):
    return ok(r) and norm(r["reply"]) in {norm(a) for a in r["answer"]}


def named_labels(reply, choices):
    hits = [(lab, p) for lab, ps in choices.items() for p in ps if has_words(reply, p)]
    keep = set()
    for lab, p in hits:
        if not any(l2 != lab and len(norm(p2)) > len(norm(p)) and has_words(p2, p) for l2, p2 in hits):
            keep.add(lab)
    return keep


def lenient(r, cut=False):
    """cut=True: also a reply cut at the reply limit (the column "+cut")."""
    if not ok(r, cut):
        return False
    reply = r["reply"]
    if r.get("kind") == "boxes":
        named = {o for o in r["objects"] if has_words(reply, o)}
        if r["gold_set"]:
            return named == set(r["gold_set"])
        return not named and any(has_words(reply, w) for w in ("empty", "nothing", "none"))
    if r.get("kind") == "mc" and r["wording"] == "B":
        got = set(norm(reply).split()) - STOP
        over = {lab: len(got & (set(norm(ps[0]).split()) - STOP)) for lab, ps in r["choices"].items()}
        best = max(over.values())
        top = [lab for lab, v in over.items() if v == best]
        return best > 0 and top == [r["label"]]
    if "choices" in r:
        return named_labels(reply, r["choices"]) == {r["label"]}
    return any(has_words(reply, a) for a in r["answer"])


def baseline(rows):
    golds = Counter(r.get("label", r.get("gold")) for r in rows)
    maj = golds.most_common(1)[0][1] / len(rows) if rows else 0
    ch = rows[0].get("choices") if rows else None
    return maj, (1 / len(ch) if ch else None)


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def pct(x):
    return f"{100 * x:5.1f}"


def main():
    folder, tags, names = sys.argv[1], sys.argv[2:4], sys.argv[4:]
    summary = []
    for name in names:
        res = {t: load(os.path.join(folder, f"{name}.{t}.jsonl")) for t in tags}
        main_rows, other = res[tags[0]], res[tags[1]]
        if not main_rows:
            continue
        lines = [f"{name}: model {tags[0]} (every wording) and {tags[1]} (strict, where scored). Percentages of the scored items.",
                 f"{'group':10s} {'wd':2s} {'items':>5s} {'strict':>6s} {'lenient':>7s} {'base':>5s} {'chance':>6s} {tags[1] + ' strict':>9s} "
                 f"{'tokens':>6s} {'spelt%':>6s} {'drop':>4s} {'cut':>4s} {'calls':>5s} {'long':>4s} {'+cut':>5s}"]
        cells = defaultdict(list)
        for r in main_rows:
            cells[r["group"], r["wording"]].append(r)
        ocells = defaultdict(list)
        for r in other:
            ocells[r["group"], r["wording"]].append(r)
        total = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])
        for (g, w), rows in sorted(cells.items()):
            live = [r for r in rows if not r["dropped"]]
            n = len(live)
            s, l = sum(map(strict, live)), sum(map(lenient, live))
            maj, ch = baseline(live)
            orows = [r for r in ocells.get((g, w), []) if not r["dropped"]]
            os_ = f"{pct(sum(map(strict, orows)) / len(orows))}" if orows else "    -"
            tokens = sum(r["tokens"] for r in rows) / len(rows)
            spelt = sum(r["spelled"] for r in rows) / max(1, sum(r["words"] for r in rows))
            cut = sum(r["cut"] > 0 for r in rows)
            calls = sum(r.get("calls", 0) > 0 for r in live)
            longr = sum(bool(r.get("truncated")) for r in live)
            pluscut = sum(lenient(r, True) for r in live)
            lines.append(f"{g:10s} {w:2s} {n:5d} {pct(s / max(1, n)):>6s} {pct(l / max(1, n)):>7s} {pct(maj):>5s} {pct(ch) if ch else '    -':>6s} {os_:>9s} "
                         f"{tokens:6.0f} {pct(spelt):>6s} {len(rows) - n:4d} {cut:4d} {calls:5d} {longr:4d} {pct(pluscut / max(1, n)):>5s}")
            t = total[w]
            t[0] += n
            t[1] += s
            t[2] += l
            t[3] += maj * n
            if orows:
                t[4] += sum(map(strict, orows))
                t[5] += len(orows)
            t[6] += len(rows) - n
        for w, t in sorted(total.items()):
            line = (f"{'ALL':10s} {w:2s} {t[0]:5d} {pct(t[1] / max(1, t[0])):>6s} {pct(t[2] / max(1, t[0])):>7s} {pct(t[3] / max(1, t[0])):>5s} {'':6s} "
                    f"{pct(t[4] / t[5]) if t[5] else '    -':>9s}")
            lines.append(line)
            summary.append(f"{name:12s} {w:2s} {t[0]:5d} {pct(t[1] / max(1, t[0])):>6s} {pct(t[2] / max(1, t[0])):>7s} {pct(t[3] / max(1, t[0])):>5s} "
                           f"{pct(t[4] / t[5]) if t[5] else '    -':>9s} {t[6]:5d}")
        if any(r.get("support_cut") for r in main_rows):
            lines.append(f"stories cut from the front: {sum(r['cut'] > 0 for r in main_rows)} prompts (all wordings), of which a supporting "
                         f"sentence was cut in {sum(bool(r.get('support_cut')) for r in main_rows)}")
        lines.append("")
        lines.append(f"most frequent replies of {tags[0]}, wording A (count, reply):")
        for rep, c in Counter(r["reply"] for r in main_rows if r["wording"] == "A" and not r["dropped"]).most_common(12):
            lines.append(f"  {c:4d}  {rep[:100]!r}")
        with open(os.path.join(folder, f"{name}.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        # ten samples: wording A of the first model, seeded, up to three of them graded right (lenient) where there are any
        pool = [r for r in main_rows if r["wording"] == "A" and not r["dropped"]]
        rng = random.Random(f"samples-{name}")
        right = [r for r in pool if lenient(r)]
        pick = rng.sample(right, min(3, len(right)))
        rest = [r for r in pool if r not in pick]
        pick += rng.sample(rest, min(10 - len(pick), len(rest)))
        out = []
        for r in pick:
            out.append(f"[{r['id']} | group {r['group']} | wording {r['wording']} | {r['tokens']} tokens | strict {strict(r)} lenient {lenient(r)}]")
            out.append(f"PROMPT: {r['prompt']}")
            out.append(f"GOLD:   {r.get('gold')!r}   accepted: {r['answer'][:4]}")
            out.append(f"REPLY:  {r['reply']!r}" + (f"   (tool calls {r['calls']})" if r.get("calls") else "") + ("   (cut at the reply limit)" if r.get("truncated") else ""))
            out.append("")
        with open(os.path.join(folder, f"{name}.samples.txt"), "w") as f:
            f.write("\n".join(out))
        print("\n".join(lines))
    head = f"{'benchmark':12s} {'wd':2s} {'items':>5s} {'strict':>6s} {'lenient':>7s} {'base':>5s} {tags[1] + ' strict':>9s} {'drop':>5s}"
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write(f"model {tags[0]} (every wording); {tags[1]} strict where scored. base = majority class of the scored items.\n" + head + "\n" + "\n".join(summary) + "\n")
    print(head, *summary, sep="\n")


if __name__ == "__main__":
    main()
