"""Scholarship record + JSONL loading."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from .normalize import resolve_deadline


@dataclass
class Scholarship:
    id: str
    name: str
    description: str
    provider: str | None = None
    url: str | None = None
    source: str | None = None
    amount_text: str | None = None
    amount_min: float | None = None
    amount_max: float | None = None
    deadline_text: str | None = None
    deadline_month: int | None = None
    deadline_day: int | None = None
    deadline_year: int | None = None
    min_gpa: float | None = None
    education_level: list[str] = field(default_factory=list)   # [] = open to all levels
    fields_of_study: list[str] = field(default_factory=list)   # [] = open to any major
    deadline: date | None = None  # resolved at load time relative to "today"

    # Field boosts for the lexical index: the name and the eligible majors are short and
    # highly informative, so their terms are repeated (a simple BM25F approximation).
    FIELD_WEIGHTS = {"name": 3, "fields": 2, "provider": 1, "description": 1}

    def index_text(self) -> dict[str, str]:
        return {
            "name": self.name or "",
            "fields": " ".join(self.fields_of_study),
            "provider": self.provider or "",
            "description": self.description or "",
        }

    def full_text(self) -> str:
        """Plain text used by the dense (semantic) encoder."""
        parts = [self.name, self.description]
        if self.fields_of_study:
            parts.append("Fields: " + ", ".join(self.fields_of_study))
        if self.education_level:
            parts.append("Level: " + ", ".join(l.replace("_", " ") for l in self.education_level))
        return ". ".join(p for p in parts if p)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("deadline", None)
        return d

    @classmethod
    def from_dict(cls, d: dict, today: date | None = None) -> "Scholarship":
        known = {k: d.get(k) for k in cls.__dataclass_fields__ if k != "deadline" and k in d}
        s = cls(**known)
        s.education_level = list(s.education_level or [])
        s.fields_of_study = list(s.fields_of_study or [])
        s.deadline = resolve_deadline(s.deadline_month, s.deadline_day, s.deadline_year, today)
        return s


def load_scholarships(path: str | Path, today: date | None = None) -> list[Scholarship]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Scholarship.from_dict(json.loads(line), today=today))
    return out


def save_scholarships(items: list[Scholarship], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in items:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
