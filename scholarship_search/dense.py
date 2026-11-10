"""Dense (semantic) encoders for the second stage of the hybrid ranker.

SentenceTransformerEncoder is the encoder from the proposal (Hugging Face
sentence-transformers, all-MiniLM-L6-v2). It needs `pip install sentence-transformers`
and downloads the model (~90 MB) on first use.

LSAEncoder (TF-IDF + truncated SVD, i.e. Latent Semantic Analysis) has no extra
dependencies and works offline. It is the automatic fallback and what the unit tests
use, so the test suite runs anywhere in a few seconds.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class LSAEncoder:
    name = "lsa"

    def __init__(self, n_components: int = 128, random_state: int = 0):
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = None
        self.svd = None

    def fit(self, texts: list[str]) -> "LSAEncoder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True,
                                          ngram_range=(1, 2), min_df=1)
        X = self.vectorizer.fit_transform(texts)
        k = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        self.svd.fit(X)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return _l2_normalize(self.svd.transform(X))


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SentenceTransformerEncoder":
        return self  # pre-trained; nothing to fit

    def encode(self, texts: list[str]) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=64, show_progress_bar=False,
                                normalize_embeddings=True)
        return np.asarray(emb, dtype=float)


def make_encoder(kind: str = "auto"):
    """kind: 'auto' (sentence-transformers if available, else LSA), 'st', or 'lsa'."""
    if kind == "lsa":
        return LSAEncoder()
    try:
        return SentenceTransformerEncoder()
    except Exception as e:  # not installed, or no network to download the model
        if kind == "st":
            raise
        log.warning("sentence-transformers unavailable (%s); falling back to LSA encoder", e)
        return LSAEncoder()
