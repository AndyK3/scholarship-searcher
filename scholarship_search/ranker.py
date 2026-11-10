"""Core algorithm: metadata filtering -> BM25 + dense candidate generation -> score fusion -> sort.

    1. Hard constraints. The student profile (GPA, level, major, minimum award, expired
       deadlines) removes ineligible scholarships before any ranking happens.
    2. Candidate generation. The top `pool` eligible docs by BM25 (exact keyword matches) are
       unioned with the top `pool` by dense cosine similarity (paraphrases: "coding" ~
       "computer science", an essay draft ~ a scholarship's mission statement).
    3. Fusion. Both scores are min-max normalised over the candidates and combined:
            hybrid = alpha * bm25_norm + (1 - alpha) * dense_norm
    4. Sorting. Results are ranked by relevance, or the top results are re-ordered by
       deadline proximity or award amount.

mode="bm25" gives the lexical baseline used in the evaluation; mode="dense" is semantic-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .bm25 import BM25Index
from .data import Scholarship
from .dense import make_encoder
from .filters import StudentProfile, is_eligible
from .text import tokenize

MODES = ("hybrid", "bm25", "dense")
SORTS = ("relevance", "deadline", "amount")


@dataclass
class SearchResult:
    scholarship: Scholarship
    score: float
    bm25: float
    dense: float


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.ones_like(x) if hi > 0 else np.zeros_like(x)
    return (x - lo) / (hi - lo)


class ScholarshipSearcher:
    def __init__(self, scholarships: list[Scholarship], encoder="auto", alpha: float = 0.6,
                 k1: float = 1.5, b: float = 0.75, today: date | None = None):
        self.docs = scholarships
        self.alpha = alpha
        self.today = today or date.today()

        weighted = []
        for s in scholarships:
            toks: list[str] = []
            for fld, text in s.index_text().items():
                toks.extend(tokenize(text) * Scholarship.FIELD_WEIGHTS[fld])
            weighted.append(toks)
        self.bm25 = BM25Index(k1=k1, b=b).fit(weighted)

        self.encoder = make_encoder(encoder) if isinstance(encoder, str) else encoder
        texts = [s.full_text() for s in scholarships]
        self.encoder.fit(texts)
        self.doc_emb = self.encoder.encode(texts)

    # ------------------------------------------------------------------ helpers
    def eligible_mask(self, profile: StudentProfile | None) -> np.ndarray:
        if profile is None:
            return np.ones(len(self.docs), dtype=bool)
        return np.array([is_eligible(s, profile, self.today) for s in self.docs], dtype=bool)

    def dense_scores(self, query: str) -> np.ndarray:
        q = self.encoder.encode([query])[0]
        return self.doc_emb @ q

    # ------------------------------------------------------------------ main entry
    def search(self, query: str = "", profile: StudentProfile | None = None, top_k: int = 10,
               mode: str = "hybrid", sort_by: str = "relevance", pool: int = 50) -> list[SearchResult]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if sort_by not in SORTS:
            raise ValueError(f"sort_by must be one of {SORTS}")

        mask = self.eligible_mask(profile)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []

        q_terms = tokenize(query)
        if not q_terms:  # filter-only browsing: everything eligible, ordered by sort key
            results = [SearchResult(self.docs[i], 0.0, 0.0, 0.0) for i in idx]
            return self._sort(results, "deadline" if sort_by == "relevance" else sort_by)[:top_k]

        bm = self.bm25.scores(q_terms)[idx]
        de = self.dense_scores(query)[idx] if mode != "bm25" else np.zeros(idx.size)

        if mode == "bm25":
            cand = np.flatnonzero(bm > 0)
            fused = bm[cand]
        elif mode == "dense":
            cand = np.argsort(-de, kind="stable")[:pool]
            fused = de[cand]
        else:
            by_bm = [i for i in np.argsort(-bm, kind="stable")[:pool] if bm[i] > 0]
            by_de = list(np.argsort(-de, kind="stable")[:pool])
            cand = np.array(sorted(set(by_bm) | set(by_de)), dtype=int)
            cand = cand[(bm[cand] > 0) | (de[cand] > 1e-6)]  # drop docs with no signal at all
            if cand.size == 0:
                return []
            fused = self.alpha * _minmax(bm[cand]) + (1 - self.alpha) * _minmax(de[cand])

        order = np.argsort(-fused, kind="stable")[:top_k]
        results = [SearchResult(self.docs[idx[cand[j]]], float(fused[j]),
                                float(bm[cand[j]]), float(de[cand[j]])) for j in order]
        return self._sort(results, sort_by)

    def _sort(self, results: list[SearchResult], sort_by: str) -> list[SearchResult]:
        if sort_by == "deadline":
            far = date.max
            return sorted(results, key=lambda r: (r.scholarship.deadline or far, -r.score))
        if sort_by == "amount":
            return sorted(results, key=lambda r: (-(r.scholarship.amount_max or 0), -r.score))
        return results
