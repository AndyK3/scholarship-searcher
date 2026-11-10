from datetime import date

import pytest

from scholarship_search.normalize import (
    extract_gpa, normalize_levels, parse_amount, parse_deadline, resolve_deadline,
)
from scholarship_search.text import tokenize


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The Nursing students") == tokenize("nurse student")


def test_tokenize_expands_abbreviations():
    toks = tokenize("STEM majors")
    assert {"engin", "scienc"} <= set(toks)


@pytest.mark.parametrize("text,expected", [
    ("$500 to $2,000", (500.0, 2000.0)),
    ("Total: $20,000; Awards: 2", (10000.0, 10000.0)),      # per-recipient, not the pot
    ("$25,000-$250,000 per year", (25000.0, 250000.0)),
    ("Up to $10k", (10000.0, 10000.0)),
    ("more than $350,000 in scholarships", (None, None)),    # program-wide total ignored
    ("Varies", (None, None)),
    (None, (None, None)),
    ("5000", (5000.0, 5000.0)),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Feb. 1 of each year", (2, 1, None)),
    ("01/31/2027", (1, 31, 2027)),
    ("April 23, 2027", (4, 23, 2027)),
    ("November 01", (11, 1, None)),
    ("Mid-March", (3, None, None)),
    ("Amounts may vary", (None, None, None)),   # "may" the verb is not May
    ("Rolling", (None, None, None)),
])
def test_parse_deadline(text, expected):
    assert parse_deadline(text) == expected


def test_resolve_deadline_rolls_recurring_dates_forward():
    today = date(2026, 11, 9)
    assert resolve_deadline(3, 1, None, today) == date(2027, 3, 1)     # already passed this year
    assert resolve_deadline(12, 1, None, today) == date(2026, 12, 1)
    assert resolve_deadline(1, 1, 2025, today) == date(2025, 1, 1)     # explicit year kept
    assert resolve_deadline(2, None, None, today) == date(2027, 2, 28)  # month-only -> month end


@pytest.mark.parametrize("text,expected", [
    ("Applicants must have a minimum 3.5 GPA", 3.5),
    ("with a GPA of 3.0 or higher", 3.0),
    ("minimum cumulative GPR of 2.5 at Texas A&M", 2.5),
    ("no GPA requirement", None),
])
def test_extract_gpa(text, expected):
    assert extract_gpa(text) == expected


def test_normalize_levels():
    assert normalize_levels(["High School", "undergrad"]) == ["high_school", "undergraduate"]
    assert normalize_levels(["any"]) == []
