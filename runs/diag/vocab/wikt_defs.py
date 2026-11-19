"""Simple English Wiktionary -> one line a sense: word, part of speech, definition (the user, 19 November, D108: "the
simple dictionary is fine if we have to keep the definition limit within relatively strict word count").

    .venv/bin/python -I runs/diag/vocab/wikt_defs.py data/dict/simplewiktionary/raw/simplewiktionary-latest-pages-articles.xml.bz2 \
        data/dict/simplewiktionary/defs.tsv

The dump is untrusted data: read as text only, with the standard library, from outside its folder. A page is kept when
its title is one word of letters; a sense is a line that starts with "#" and not "#:" or "#*" under a heading that
names a part of speech. Templates, links, markup and brackets are stripped; a sense left without three letters is
dropped. Senses stay in the page's order (the first is the commonest in most pages)."""
import bz2
import re
import sys
from collections import Counter

POS = {"noun": "noun", "verb": "verb", "adjective": "adj", "adverb": "adv", "pronoun": "pron", "preposition": "prep",
       "conjunction": "conj", "determiner": "det", "interjection": "interj", "proper noun": "name", "number": "num",
       "numeral": "num", "article": "det", "contraction": "contr", "auxiliary verb": "verb", "modal verb": "verb"}
HEAD = re.compile(r"^=+\s*(.*?)\s*=+\s*$")
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]|]*)\]\]")
TAG = re.compile(r"<ref[^>]*>.*?</ref>|<[^>]+>", re.S)


def clean(s):
    s = s.replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ").replace("&amp;", "&")
    s = TAG.sub(" ", s)
    for _ in range(4):  # templates inside templates
        s = TEMPLATE.sub(" ", s)
    s = LINK.sub(r"\1", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"\([^()]*\)", " ", s)
    return " ".join(s.split()).strip(" ;:")


src, out = sys.argv[1:3]
pages = senses = 0
kinds = Counter()
with bz2.open(src, "rt", encoding="utf-8", errors="replace") as f, open(out, "w", encoding="utf-8") as o:
    title, pos, text_on = None, None, False
    for line in f:
        t = line.strip()
        if t.startswith("<title>"):
            title, pos = t[7:t.find("</title>")], None
            title = title if re.fullmatch(r"[A-Za-z]+", title) else None
            pages += title is not None
            continue
        if title is None:
            continue
        if "<text" in t:
            t = t[t.find(">", t.find("<text")) + 1:]
        m = HEAD.match(t)
        if m:
            pos = POS.get(m.group(1).lower())
            continue
        if pos and t.startswith("#") and not t.startswith(("#:", "#*", "##")):
            d = clean(t[1:])
            if len(re.findall(r"[A-Za-z]", d)) >= 3 and "\t" not in d:
                o.write(f"{title}\t{pos}\t{d}\n")
                senses += 1
                kinds[pos] += 1
print(f"{pages} one-word pages, {senses} senses kept: {dict(kinds.most_common())}")
