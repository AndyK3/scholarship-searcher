import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scholarship_search import Scholarship  # noqa: E402
from scholarship_search.normalize import resolve_deadline  # noqa: E402

TODAY = date(2026, 11, 9)


def make(id, name, desc, gpa=None, levels=(), fields=(), amount=None, deadline=None):
    s = Scholarship(id=id, name=name, description=desc, min_gpa=gpa,
                    education_level=list(levels), fields_of_study=list(fields),
                    amount_max=amount, amount_min=amount)
    if deadline:
        s.deadline_month, s.deadline_day, s.deadline_year = deadline
        s.deadline = resolve_deadline(*deadline, today=TODAY)
    return s


@pytest.fixture
def tiny_corpus():
    """Small hand-made corpus with known answers for each test query."""
    return [
        make("cs", "Women in Computer Science Scholarship",
             "For female undergraduates majoring in computer science or software engineering.",
             gpa=3.0, levels=["undergraduate"], fields=["computer science"], amount=5000,
             deadline=(3, 1, None)),
        make("nurse", "Future Nurses Award",
             "Supports nursing students who plan to work in rural hospitals and clinics.",
             gpa=2.5, levels=["undergraduate"], fields=["nursing"], amount=2000, deadline=(1, 15, None)),
        make("grad_stem", "Graduate Research Fellowship in STEM",
             "Funding for doctoral students conducting research in science, engineering or mathematics.",
             gpa=3.5, levels=["graduate"], fields=["stem"], amount=37000, deadline=(10, 21, None)),
        make("art", "Young Artists Prize",
             "High school seniors submit a portfolio of painting, drawing or sculpture.",
             levels=["high_school"], fields=["art"], amount=1000, deadline=(2, 1, None)),
        make("open", "Community Leadership Scholarship",
             "Open to all majors. Applicants write an essay about volunteering and leading service "
             "projects in their community.", amount=2500),
        make("expired", "Old Engineering Award", "Engineering students. Deadline has passed.",
             fields=["engineering"], amount=3000, deadline=(1, 1, 2025)),
    ]
