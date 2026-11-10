import pytest
from conftest import TODAY

from scholarship_search import ScholarshipSearcher, StudentProfile
from scholarship_search.dense import LSAEncoder


@pytest.fixture
def searcher(tiny_corpus):
    return ScholarshipSearcher(tiny_corpus, encoder=LSAEncoder(), today=TODAY)


def ids(results):
    return [r.scholarship.id for r in results]


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
def test_keyword_query_ranks_obvious_match_first(searcher, mode):
    assert ids(searcher.search("computer science scholarship for women", mode=mode))[0] == "cs"
    assert ids(searcher.search("nursing", mode=mode))[0] == "nurse"
    assert ids(searcher.search("painting portfolio", mode=mode))[0] == "art"


def test_essay_style_query(searcher):
    essay = ("I organized food drives and led volunteer service projects in my neighborhood, "
             "and I want to keep leading in my community.")
    assert ids(searcher.search(essay, mode="hybrid"))[0] == "open"


def test_profile_filters_are_hard_constraints(searcher):
    res = searcher.search("engineering research", profile=StudentProfile(gpa=3.0))
    assert "grad_stem" not in ids(res)       # requires 3.5
    assert "expired" not in ids(res)         # deadline passed
    res = searcher.search("engineering research", profile=StudentProfile(gpa=3.8, education_level="graduate"))
    assert ids(res)[0] == "grad_stem"


def test_bm25_mode_only_returns_keyword_matches(searcher):
    assert ids(searcher.search("rural hospitals", mode="bm25")) == ["nurse"]


def test_sort_by_amount_and_deadline(searcher):
    res = searcher.search("scholarship students", top_k=10, sort_by="amount")
    amounts = [r.scholarship.amount_max or 0 for r in res]
    assert amounts == sorted(amounts, reverse=True)
    res = searcher.search("scholarship students", top_k=10, sort_by="deadline")
    dates = [r.scholarship.deadline for r in res if r.scholarship.deadline]
    assert dates == sorted(dates)


def test_empty_query_browses_eligible_by_deadline(searcher):
    res = searcher.search("", profile=StudentProfile(education_level="undergraduate"))
    assert set(ids(res)) == {"cs", "nurse", "open"}
    assert ids(res)[0] == "nurse"  # Jan 15 comes before Mar 1


def test_no_eligible_docs_returns_empty(searcher):
    p = StudentProfile(gpa=1.0, education_level="graduate", strict=True)
    assert searcher.search("research", profile=p) == []


def test_query_with_no_signal_returns_nothing(searcher):
    assert searcher.search("xylophone quantum walrus") == []


def test_invalid_args(searcher):
    with pytest.raises(ValueError):
        searcher.search("x", mode="nope")
    with pytest.raises(ValueError):
        searcher.search("x", sort_by="nope")
