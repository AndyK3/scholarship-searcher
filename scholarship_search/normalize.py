"""Turn messy scraped strings into structured metadata.

Scholarship pages state amounts, deadlines and GPA requirements in free text
("Up to $5,000 new / up to $8,000 returning", "Feb. 1 of each year", "3.0 GPA or higher").
These helpers parse them into numbers/dates that the metadata filters and sorters use.
They are shared by the crawler and by scripts/build_dataset.py.
"""
from __future__ import annotations

import re
from datetime import date

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))

EDUCATION_LEVELS = ("high_school", "undergraduate", "graduate")

# ---------------------------------------------------------------- amounts

_MONEY_RE = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s*(k|million|m\b)?", re.I)
_TOTAL_AWARDS_RE = re.compile(r"total:\s*\$\s?([\d,]+).*?awards:\s*([\d,]+)", re.I)
_AGGREGATE_HINTS = ("in scholarships", "annual total", "totaling", "more than $")


def _to_number(num: str, suffix: str | None) -> float:
    value = float(num.replace(",", ""))
    if suffix:
        s = suffix.lower()
        if s == "k":
            value *= 1_000
        elif s in ("million", "m"):
            value *= 1_000_000
    return value


def parse_amount(text: str | None) -> tuple[float | None, float | None]:
    """Return (min, max) award in dollars per recipient, or (None, None) if unknown.

    >>> parse_amount("$500 to $2,000")
    (500.0, 2000.0)
    >>> parse_amount("Total: $20,000; Awards: 2")
    (10000.0, 10000.0)
    """
    if not text:
        return None, None
    t = text.strip()
    m = _TOTAL_AWARDS_RE.search(t)
    if m:  # aggregator style: total pot / number of awards = per-recipient amount
        total, n = float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))
        per = round(total / n, 2) if n else total
        return per, per
    low = t.lower()
    values = [_to_number(n, s) for n, s in _MONEY_RE.findall(t)]
    if not values and re.fullmatch(r"[\d,]+", t):
        values = [float(t.replace(",", ""))]
    if not values:
        return None, None
    if any(h in low for h in _AGGREGATE_HINTS) and len(values) == 1:
        return None, None  # a program-wide total, not what one student receives
    return min(values), max(values)


# ---------------------------------------------------------------- deadlines

_MDY_NUM_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_MONTH_DAY_RE = re.compile(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?", re.I)
_MONTH_ONLY_RE = re.compile(rf"\b({_MONTH_RE})\b", re.I)


def parse_deadline(text: str | None) -> tuple[int | None, int | None, int | None]:
    """Return (month, day, year) where year/day may be None (recurring / month-only).

    >>> parse_deadline("Feb. 1 of each year")
    (2, 1, None)
    >>> parse_deadline("01/31/2027")
    (1, 31, 2027)
    """
    if not text:
        return None, None, None
    m = _MDY_NUM_RE.search(text)
    if m:
        mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return mo, d, y
    m = _MONTH_DAY_RE.search(text)
    if m:
        mo = MONTHS[m.group(1).lower()]
        d = int(m.group(2))
        y = int(m.group(3)) if m.group(3) else None
        if 1 <= d <= 31:
            return mo, d, y
    for m in _MONTH_ONLY_RE.finditer(text):
        word = m.group(1)
        if word.lower() == "may" and word != "May":
            continue  # the verb "may", not the month
        return MONTHS[word.lower()], None, None
    return None, None, None


def resolve_deadline(month: int | None, day: int | None, year: int | None,
                     today: date | None = None) -> date | None:
    """Concrete date of the next deadline. Recurring (no year) deadlines roll forward to the
    next occurrence on/after `today`; month-only deadlines use the last day of that month."""
    if month is None:
        return None
    today = today or date.today()
    if day is None:
        day = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]

    def safe(y: int) -> date:
        d = min(day, 28) if month == 2 and day > 28 and not _leap(y) else day
        return date(y, month, d)

    if year is not None:
        return safe(year)
    candidate = safe(today.year)
    return candidate if candidate >= today else safe(today.year + 1)


def _leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


# ---------------------------------------------------------------- GPA / level / field

_GPA_RES = [
    re.compile(r"(?:minimum|min\.?|at least|cumulative)\s+(?:of\s+)?(?:a\s+)?([1-4]\.\d{1,2})", re.I),
    re.compile(r"([1-4]\.\d{1,2})\s*(?:\w+\s+){0,2}(?:gpa|gpr|grade point)", re.I),
    re.compile(r"(?:gpa|gpr|grade point average)\s+(?:of\s+)?([1-4]\.\d{1,2})", re.I),
]


def extract_gpa(text: str | None) -> float | None:
    """Find a minimum-GPA requirement in free text; returns the smallest one mentioned."""
    if not text:
        return None
    found = [float(m) for rx in _GPA_RES for m in rx.findall(text)]
    found = [g for g in found if 1.0 <= g <= 4.5]
    return min(found) if found else None


_LEVEL_PATTERNS = {
    "high_school": re.compile(r"high school|secondary school|graduating senior|incoming freshm", re.I),
    "undergraduate": re.compile(r"undergrad|bachelor|college (?:student|freshm|sophomore|junior|senior)|"
                                r"sophomore|junior|first-year college|community college|associate", re.I),
    "graduate": re.compile(r"graduate student|grad student|master|doctoral|ph\.?d|professional school|"
                           r"law school|medical school|\bmba\b|fellowship", re.I),
}


def infer_education_levels(text: str | None) -> list[str]:
    if not text:
        return []
    return [lvl for lvl, rx in _LEVEL_PATTERNS.items() if rx.search(text)]


def normalize_levels(levels) -> list[str]:
    """Map whatever the source said to our 3 canonical levels. [] means unknown/any."""
    if not levels:
        return []
    out = []
    for lv in levels:
        lv = str(lv).lower().replace("-", "_").replace(" ", "_")
        if lv in ("any", "all"):
            return []
        if lv in ("highschool", "high_school", "hs"):
            lv = "high_school"
        elif lv.startswith("undergrad") or lv in ("college", "bachelors"):
            lv = "undergraduate"
        elif lv.startswith("grad") or lv in ("masters", "phd", "doctoral", "professional"):
            lv = "graduate"
        if lv in EDUCATION_LEVELS and lv not in out:
            out.append(lv)
    return out


def normalize_fields(fields) -> list[str]:
    """Lowercase field-of-study labels. [] means open to any major."""
    if not fields:
        return []
    out = []
    for f in fields:
        f = str(f).strip().lower()
        if f in ("any", "all", "all majors", "any major", ""):
            return []
        if f not in out:
            out.append(f)
    return out
