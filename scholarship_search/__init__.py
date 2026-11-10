"""Scholarship Searcher: hybrid BM25 + semantic retrieval with metadata filtering."""
from .bm25 import BM25Index
from .data import Scholarship, load_scholarships
from .filters import StudentProfile, field_matches, is_eligible
from .ranker import ScholarshipSearcher, SearchResult

__all__ = [
    "BM25Index", "Scholarship", "load_scholarships", "StudentProfile", "field_matches",
    "is_eligible", "ScholarshipSearcher", "SearchResult",
]
