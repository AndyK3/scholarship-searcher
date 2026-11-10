"""Scholarship Searcher demo: builds the index and runs sample searches.

    python main.py
"""
from datetime import date

from scholarship_search import ScholarshipSearcher, StudentProfile, load_scholarships

TODAY = date(2026, 11, 9)  # fixed so the demo output is reproducible


def show(title, results):
    print(f"\n=== {title}")
    if not results:
        print("  (no results)")
    for rank, r in enumerate(results, 1):
        s = r.scholarship
        amount = f"${s.amount_max:,.0f}" if s.amount_max else "amount varies"
        print(f"  {rank}. {s.name}  ({amount}, score {r.score:.3f}, id {s.id})")


def main():
    docs = load_scholarships("data/scholarships.jsonl", today=TODAY)
    print(f"Loaded {len(docs)} scholarships")

    searcher = ScholarshipSearcher(docs, encoder="lsa", today=TODAY)
    print(f"Built BM25 inverted index: {len(searcher.bm25.postings)} terms, "
          f"avg doc length {searcher.bm25.avgdl:.1f} tokens")

    # 1. keyword query, BM25 baseline vs. hybrid ranker
    q = "computer science scholarship for women"
    show(f'"{q}" (BM25 only)', searcher.search(q, top_k=3, mode="bm25"))
    show(f'"{q}" (hybrid)', searcher.search(q, top_k=3, mode="hybrid"))

    # 2. same kind of query with metadata filters (GPA + education level)
    profile = StudentProfile(gpa=3.2, education_level="undergraduate")
    show('"nursing" with GPA 3.2, undergraduate', searcher.search("nursing", profile=profile, top_k=3))

    # 3. natural-language / essay-style query
    q = "I want to become a doctor serving Native American communities"
    show(f'"{q}"', searcher.search(q, top_k=3))

    # 4. results sorted by award amount instead of relevance
    show('"engineering" sorted by award amount', searcher.search("engineering", top_k=3, sort_by="amount"))


if __name__ == "__main__":
    main()
