"""Okapi BM25 over an inverted index, implemented from scratch.

score(D, Q) = sum_{t in Q} qtf(t) * IDF(t) * tf(t,D) * (k1 + 1) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
IDF(t)      = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )     (Lucene variant; always > 0)
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)  # term -> {doc_id: tf}
        self.doc_len: np.ndarray = np.zeros(0)
        self.avgdl = 0.0
        self.N = 0

    def fit(self, docs: list[list[str]]) -> "BM25Index":
        self.N = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.N else 0.0
        self.postings = defaultdict(dict)
        for doc_id, toks in enumerate(docs):
            for term, tf in Counter(toks).items():
                self.postings[term][doc_id] = tf
        return self

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def idf(self, term: str) -> float:
        df = self.df(term)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)

    def scores(self, query_terms: list[str]) -> np.ndarray:
        """BM25 score for every document (term-at-a-time accumulation)."""
        acc = np.zeros(self.N)
        if not self.N:
            return acc
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for term, qtf in Counter(query_terms).items():
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            ids = np.fromiter(plist.keys(), dtype=int, count=len(plist))
            tfs = np.fromiter(plist.values(), dtype=float, count=len(plist))
            acc[ids] += qtf * idf * tfs * (self.k1 + 1) / (tfs + norm[ids])
        return acc

    def top_k(self, query_terms: list[str], k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query_terms)
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]
