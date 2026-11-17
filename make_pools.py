"""Rebuilds `slm/pools.txt`: the long lists of names and things that passages draw from
(`slm.tasks.World.open`), read off the story corpus. Of the words of the vocabulary:

    names   are capitalised inside a sentence nine times in ten ("Lily", "Timmy", "Whiskers")
    things  stand mostly after the / a / his / her and mostly before the end of a clause or a
            verb ("ball", "garden", "squirrel"); plurals of other words are left out

    python make_pools.py data/tinystories/TinyStoriesV2-GPT4-train.txt

Reads the first 120 MB. The lists are heuristic: a passage needs a word that can follow "the",
not a dictionary's noun."""
import re
import sys
from collections import Counter
from pathlib import Path

DET = {"the", "a", "an", "his", "her", "my", "their", "your", "this", "that"}
END = {".", ",", "!", "?", "and", "was", "is", "to", "in", "on", "with", "for", "at", "from", "were", "had", "that", "but", "so", "said"}
NOT = set("once yes mrs god papa mama mom dad mommy daddy grandma grandpa monday tuesday wednesday thursday friday saturday sunday "
          "christmas halloween english wow hey yay mmm whee bop".split())  # capitalised, and no one's name


def main():
    here = Path(__file__).parent
    words = set((here / "slm/words.txt").read_text().split())
    with open(sys.argv[1], encoding="utf-8", errors="ignore") as f:
        toks = re.findall(r"[A-Za-z]+|[.,!?]", f.read(120_000_000))
    total, cap, det, tail, mid = Counter(), Counter(), Counter(), Counter(), Counter()
    prev = "."
    for i, t in enumerate(toks):
        low = t.lower()
        if low in words:
            total[low] += 1
            if prev not in (".", "!", "?"):  # inside a sentence
                mid[low] += 1
                cap[low] += t[0].isupper() and len(t) > 1
            det[low] += prev.lower() in DET
            tail[low] += i + 1 < len(toks) and toks[i + 1].lower() in END
        prev = t
    often = lambda ws: sorted(ws, key=lambda w: -total[w])
    names = often(w for w in total if mid[w] >= 60 and cap[w] / mid[w] > 0.9 and len(w) >= 3 and w not in NOT)
    things = often(w for w in total if total[w] >= 300 and det[w] / total[w] > 0.45 and tail[w] / total[w] > 0.45 and len(w) >= 3 and w not in names and w not in NOT
                   and not (w.endswith("s") and w[:-1] in words) and not (w.endswith("es") and w[:-2] in words) and not w.endswith("ing"))
    (here / "slm/pools.txt").write_text(f"name {' '.join(names)}\nthing {' '.join(things)}\n")
    print(f"{len(names)} names, {len(things)} things")


if __name__ == "__main__":
    main()
