from conftest import TODAY

from scholarship_search import StudentProfile, field_matches, is_eligible


def by_id(corpus):
    return {s.id: s for s in corpus}


def test_gpa_filter(tiny_corpus):
    d = by_id(tiny_corpus)
    p = StudentProfile(gpa=3.2)
    assert is_eligible(d["cs"], p, TODAY)            # needs 3.0
    assert not is_eligible(d["grad_stem"], p, TODAY)  # needs 3.5
    assert is_eligible(d["open"], p, TODAY)          # no GPA stated -> kept (lenient)
    assert not is_eligible(d["open"], StudentProfile(gpa=3.2, strict=True), TODAY)


def test_level_filter(tiny_corpus):
    d = by_id(tiny_corpus)
    p = StudentProfile(education_level="high_school")
    assert is_eligible(d["art"], p, TODAY)
    assert not is_eligible(d["cs"], p, TODAY)
    assert is_eligible(d["open"], p, TODAY)


def test_field_filter_uses_groups_and_stems():
    assert field_matches("computer science", ["stem"])
    assert field_matches("mechanical engineering", ["engineering"])
    assert field_matches("Nursing", ["nursing"])
    assert field_matches("history", [])          # open to any major
    assert not field_matches("art", ["nursing", "stem"])


def test_amount_and_expired_filters(tiny_corpus):
    d = by_id(tiny_corpus)
    assert not is_eligible(d["art"], StudentProfile(min_amount=2000), TODAY)
    assert is_eligible(d["cs"], StudentProfile(min_amount=2000), TODAY)
    assert not is_eligible(d["expired"], StudentProfile(), TODAY)
    assert is_eligible(d["expired"], StudentProfile(exclude_expired=False), TODAY)
