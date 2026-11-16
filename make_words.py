"""Build the word list: every word the task generator leans on, then the most common words of a
text corpus, up to --n words in all.

    python make_words.py data/tinystories/TinyStoriesV2-GPT4-valid.txt > slm/words.txt

A task word is a letter run that shows up as a whole word in at least one turn in a thousand,
which keeps the grammar ("what", "remember") and the word pools and leaves random strings out.
"""
import argparse
import random
import re
import sys
from collections import Counter

from slm.tasks import ATTRS, NAMES, WORDS, conversation
from slm.tok import VOCAB, Vocab


def task_words(n_convs=300, share=1e-3):
    texts = []
    for i in range(n_convs):
        conv = conversation(random.Random(f"words-{i}"), 4096, 128)
        texts += [text for t in conv.turns for text in (t.prompt, t.answer)]
    turns = len(texts)
    runs = sorted({w for text in texts for w in re.findall(r"[a-z]+", text)})
    tok = Vocab(runs)  # count only the places where the run would be a word token
    used = Counter(tok.words[t - VOCAB] for text in texts for t in tok.enc(text) if t >= VOCAB)
    pools = dict.fromkeys(WORDS + NAMES + ATTRS)
    return list(pools) + [w for w, c in used.most_common() if c >= share * turns and w not in pools]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", help="plain text to take the common words from")
    ap.add_argument("--n", type=int, default=4096)
    a = ap.parse_args()
    words = task_words()
    print(f"{len(words)} task words", file=sys.stderr)
    with open(a.corpus, encoding="utf-8", errors="replace") as f:
        common = Counter(re.findall(r"[a-z]+", f.read().lower()))
    for w, _ in common.most_common():
        if len(words) >= a.n:
            break
        if w not in words and w != "endoftext":
            words.append(w)
    print("\n".join(words))


if __name__ == "__main__":
    main()
