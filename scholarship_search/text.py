"""Text processing: tokenization, stopword removal, stemming, light query expansion.

The same pipeline is applied to documents and queries so that BM25 term matching is
consistent (e.g. "nursing" in a query matches "nurse" in a document via the Porter stem).
"""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import PorterStemmer

_STEMMER = PorterStemmer()

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself just
    me more most my no nor not now of off on once only or other our ours out over own same she
    should so some such than that the their them then there these they this those through to too
    under until up very was we were what when where which while who whom why will with would you
    your yours i'm im want looking need""".split()
)

# Domain abbreviations that students commonly type. Expansion is applied to both
# documents and queries, so "STEM" in a listing matches "engineering" in a query.
EXPANSIONS = {
    "stem": ["science", "technology", "engineering", "mathematics"],
    "cs": ["computer", "science"],
    "cse": ["computer", "science", "engineering"],
    "ece": ["electrical", "computer", "engineering"],
    "math": ["mathematics"],
    "hbcu": ["historically", "black", "college"],
    "mba": ["business", "administration"],
    "hs": ["high", "school"],
    "undergrad": ["undergraduate"],
    "grad": ["graduate"],
    "phd": ["doctoral", "graduate"],
    "gpa": [],  # extremely common, carries no topical signal
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


@lru_cache(maxsize=50_000)
def stem(token: str) -> str:
    if token.replace(".", "").isdigit():
        return token
    return _STEMMER.stem(token)


def raw_tokens(text: str) -> list[str]:
    """Lowercase and split into alphanumeric tokens (keeps decimals like 3.5)."""
    return _TOKEN_RE.findall((text or "").lower())


def tokenize(text: str, expand: bool = True) -> list[str]:
    """Full analysis pipeline -> list of stemmed index terms."""
    out: list[str] = []
    for tok in raw_tokens(text):
        if tok in STOPWORDS:
            continue
        if expand and tok in EXPANSIONS:
            if tok not in ("gpa",):
                out.append(stem(tok))
            out.extend(stem(t) for t in EXPANSIONS[tok])
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        out.append(stem(tok))
    return out
