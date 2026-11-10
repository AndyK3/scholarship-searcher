import math

import numpy as np
import pytest

from scholarship_search.bm25 import BM25Index


def test_bm25_matches_hand_computed_score():
    docs = [["appl", "banana"], ["appl", "appl", "cherri"], ["banana"]]
    idx = BM25Index(k1=1.5, b=0.75).fit(docs)
    N, avgdl = 3, (2 + 3 + 1) / 3
    # term "appl": df=2
    idf = math.log((N - 2 + 0.5) / (2 + 0.5) + 1)
    def part(tf, dl):
        return idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
    expected = np.array([part(1, 2), part(2, 3), 0.0])
    np.testing.assert_allclose(idx.scores(["appl"]), expected, rtol=1e-9)


def test_rarer_terms_get_higher_idf():
    idx = BM25Index().fit([["a", "b"], ["a"], ["a", "c"]])
    assert idx.idf("b") > idx.idf("a") > 0


def test_unknown_term_scores_zero_and_top_k_skips_zeros():
    idx = BM25Index().fit([["x"], ["y"]])
    assert idx.scores(["zzz"]).sum() == 0
    assert idx.top_k(["x"], k=5) == [(0, pytest.approx(idx.scores(["x"])[0]))]


def test_length_normalization_prefers_shorter_doc_at_equal_tf():
    idx = BM25Index(b=0.75).fit([["t", "f1", "f2", "f3", "f4"], ["t"]])
    s = idx.scores(["t"])
    assert s[1] > s[0]


def test_b_zero_disables_length_normalization():
    idx = BM25Index(b=0.0).fit([["t", "f1", "f2", "f3"], ["t"]])
    s = idx.scores(["t"])
    assert s[0] == pytest.approx(s[1])
