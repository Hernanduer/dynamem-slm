"""Rebuilds `slm/pools.txt`: the long lists of names and things that passages draw from
(`slm.tasks.World.open`), read off the story corpus. Of the words of the vocabulary:

    names   are capitalised inside a sentence nine times in ten ("Lily", "Timmy", "Whiskers")
    things  stand mostly after the / a / his / her and mostly before the end of a clause or a
            verb ("ball", "garden", "squirrel"); plurals of other words are left out

    python make_pools.py data/tinystories/TinyStoriesV2-GPT4-train.txt [--words LIST] [--mb 120] [--out FILE]

Reads the first 120 MB, a piece at a time. The lists are heuristic: a passage needs a word that
can follow "the", not a dictionary's noun. A word needs a fixed number of sightings to be judged
(60 inside a sentence for a name, 300 for a thing), so the rarer words of a longer word list
need more text: the list of 8,192 words was read with `--mb 480`. A model draws only the pool
words its own vocabulary has (`World.open`), so one file serves word lists of any length."""
import argparse
import re
from collections import Counter
from pathlib import Path

DET = {"the", "a", "an", "his", "her", "my", "their", "your", "this", "that"}
END = {".", ",", "!", "?", "and", "was", "is", "to", "in", "on", "with", "for", "at", "from", "were", "had", "that", "but", "so", "said"}
NOT = set("once yes mrs god papa mama mom dad mommy daddy grandma grandpa monday tuesday wednesday thursday friday saturday sunday "
          "christmas halloween english wow hey yay mmm whee bop".split())  # capitalised, and no one's name


def main():
    here = Path(__file__).parent
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--words", default=here / "slm/words.txt", help="the word list whose names and things are wanted")
    ap.add_argument("--mb", type=int, default=120, help="megabytes of the corpus to read")
    ap.add_argument("--out", default=here / "slm/pools.txt")
    a = ap.parse_args()
    words = set(Path(a.words).read_text().split())
    total, cap, det, tail, mid = Counter(), Counter(), Counter(), Counter(), Counter()
    prev, held, left = ".", None, a.mb * 1_000_000
    with open(a.corpus, encoding="utf-8", errors="ignore") as f:
        while left > 0:
            lines = f.readlines(min(left, 8_000_000))  # whole lines: no word is cut, and the text is never in memory at once
            if not lines:
                break
            left -= sum(map(len, lines))
            toks = [held] * (held is not None) + re.findall(r"[A-Za-z]+|[.,!?]", "".join(lines))
            held = toks.pop() if left > 0 and toks else None  # the last token waits for the piece that holds what follows it
            for i, t in enumerate(toks):
                low = t.lower()
                if low in words:
                    after = toks[i + 1] if i + 1 < len(toks) else held
                    total[low] += 1
                    if prev not in (".", "!", "?"):  # inside a sentence
                        mid[low] += 1
                        cap[low] += t[0].isupper() and len(t) > 1
                    det[low] += prev.lower() in DET
                    tail[low] += after is not None and after.lower() in END
                prev = t
    often = lambda ws: sorted(ws, key=lambda w: -total[w])
    names = often(w for w in total if mid[w] >= 60 and cap[w] / mid[w] > 0.9 and len(w) >= 3 and w not in NOT)
    things = often(w for w in total if total[w] >= 300 and det[w] / total[w] > 0.45 and tail[w] / total[w] > 0.45 and len(w) >= 3 and w not in names and w not in NOT
                   and not (w.endswith("s") and w[:-1] in words) and not (w.endswith("es") and w[:-2] in words) and not w.endswith("ing"))
    Path(a.out).write_text(f"name {' '.join(names)}\nthing {' '.join(things)}\n")
    print(f"{len(names)} names, {len(things)} things")


if __name__ == "__main__":
    main()
