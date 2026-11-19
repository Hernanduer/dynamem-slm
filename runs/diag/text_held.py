"""Held-out text of the sources of the mixed corpus (runs/colab/mix_text.py), laid out as the mix lays its texts out,
one file a source in the layout slm.stories.Corpus reads: what runs/diag/text_loss.py scores models on.

    .venv/bin/python -I runs/diag/text_held.py data/samples-2026-11-18 slm/words.txt

Reads the samples of 18 November (D088) as data and writes SAMPLES/held/NAME.txt:
    tinydialogues       its validation file
    simplestories       its test split
    helen-conversation  TinyHelen's test and validation conversations
    helen-book, helen-textbook   its test files
    helen-wiki, helen-web        its test files of two kinds of text that are NOT in the mix at all
    tatoeba             the sentences the mix did not take: the same filter (every word among the first 4,096 of WORDS)
                        and the same shuffle, from text 60,000 on (the export read here has the md5 of the runtime's)
TinyHelen's instructions have no held-out split, so they are not here; TinyStories has its own held-out file.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mix_text", os.path.join(HERE, "..", "colab", "mix_text.py"))
mix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mix)


def main():
    S, words = sys.argv[1], set(open(sys.argv[2]).read().split()[:4096])
    H = os.path.join(S, "tinyhelen")
    parts = {
        "tinydialogues": mix.dialogues(os.path.join(S, "tinydialogues", "val.txt")),
        "simplestories": mix.stories(os.path.join(S, "simplestories", "test.parquet"), 10**9),
        "helen-conversation": (t for f in ("test-conversation0000.jsonl", "validation-conversation0000.jsonl") for t in mix.rewritten(os.path.join(H, f))),
        "helen-book": mix.rewritten(os.path.join(H, "test-book0000.jsonl")),
        "helen-textbook": mix.rewritten(os.path.join(H, "test-textbook0000.jsonl")),
        "helen-wiki": mix.rewritten(os.path.join(H, "test-wiki0000.jsonl")),
        "helen-web": mix.rewritten(os.path.join(H, "test-web0000.jsonl")),
        "tatoeba": (t for i, t in enumerate(mix.sentences(os.path.join(S, "tatoeba", "eng_sentences.tsv.bz2"), words, 10**9)) if i >= 60_000),
    }
    os.makedirs(os.path.join(S, "held"), exist_ok=True)
    for name, texts in parts.items():
        path, n, size = os.path.join(S, "held", name + ".txt"), 0, 0
        with open(path + ".part", "w", encoding="utf-8") as f:
            for t in texts:
                f.write(t + "\n" + mix.END + "\n")
                n, size = n + 1, size + len(t)
        os.replace(path + ".part", path)
        print(f"{name:20s} {n:7d} texts  {size:11,d} characters", flush=True)


if __name__ == "__main__":
    main()
