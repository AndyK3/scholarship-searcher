"""Metadata hard constraints: GPA, education level, field of study, award size, deadline.

By default a scholarship whose page does not state a constraint is kept (lenient mode):
a missing GPA requirement usually means there is none. strict=True drops unknowns instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .data import Scholarship
from .text import tokenize

# Broad labels used on listing sites that cover many specific majors.
FIELD_GROUPS = {
    "stem": {"science", "technology", "engineering", "mathematics", "math", "computer science",
             "chemistry", "biology", "physics", "biochemistry", "chemical engineering",
             "electrical engineering", "mechanical engineering", "computer engineering",
             "computer information systems", "data science", "statistics"},
    "healthcare": {"health care", "nursing", "medicine", "public health", "pre-med", "dentistry",
                   "health administration", "health policy", "pharmacy"},
    "business": {"business", "business administration", "accounting", "finance", "marketing",
                 "economics", "mba", "management"},
    "humanities": {"humanities", "history", "english", "philosophy", "literature", "art", "music"},
}
FIELD_GROUPS["health care"] = FIELD_GROUPS["healthcare"]


@dataclass
class StudentProfile:
    gpa: float | None = None
    education_level: str | None = None      # high_school | undergraduate | graduate
    field_of_study: str | None = None       # free text, e.g. "computer science"
    min_amount: float | None = None         # only show awards worth at least this much
    exclude_expired: bool = True
    strict: bool = False


def _stems(text: str) -> set[str]:
    return set(tokenize(text, expand=False))


def field_matches(student_field: str, scholarship_fields: list[str]) -> bool:
    if not scholarship_fields:          # open to any major
        return True
    sf = student_field.strip().lower()
    s_stems = _stems(sf)
    for f in scholarship_fields:
        f = f.lower()
        if f == sf:
            return True
        group = FIELD_GROUPS.get(f)
        if group and (sf in group or any(_stems(g) <= s_stems or s_stems <= _stems(g) for g in group)):
            return True
        # the student's field belongs to a group listed by the scholarship, or vice versa
        if sf in FIELD_GROUPS and f in FIELD_GROUPS[sf]:
            return True
        f_stems = _stems(f)
        if f_stems and (f_stems <= s_stems or s_stems <= f_stems):
            return True
    return False


def is_eligible(s: Scholarship, p: StudentProfile, today: date | None = None) -> bool:
    today = today or date.today()

    if p.gpa is not None:
        if s.min_gpa is None:
            if p.strict:
                return False
        elif p.gpa < s.min_gpa:
            return False

    if p.education_level:
        if not s.education_level:
            if p.strict:
                return False
        elif p.education_level not in s.education_level:
            return False

    if p.field_of_study:
        if not s.fields_of_study and p.strict:
            return False
        if not field_matches(p.field_of_study, s.fields_of_study):
            return False

    if p.min_amount is not None:
        if s.amount_max is None:
            if p.strict:
                return False
        elif s.amount_max < p.min_amount:
            return False

    if p.exclude_expired and s.deadline is not None and s.deadline < today:
        return False

    return True
