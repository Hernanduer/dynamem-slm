"""Normalising and matching replies (standard library only)."""
import string

PUNCT = str.maketrans({c: " " for c in string.punctuation})


def norm(text):
    """Lower-case, punctuation to spaces, single spaces."""
    return " ".join(text.lower().translate(PUNCT).split())


def has_words(reply, phrase):
    """phrase appears in reply as whole words (both normalised)."""
    r, p = f" {norm(reply)} ", f" {norm(phrase)} "
    return p.strip() != "" and p in r
