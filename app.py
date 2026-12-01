from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from scholarship_search import ScholarshipSearcher, StudentProfile, load_scholarships

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
LEVEL_LABELS = {"high_school": "High School", "undergraduate": "Undergraduate", "graduate": "Graduate"}

today = date.today()
docs = load_scholarships(BASE_DIR / "data" / "scholarships.jsonl", today=today)
searcher = ScholarshipSearcher(docs, encoder="lsa", today=today)

app = FastAPI(title="Scholarship Searcher")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def to_json(result):
    s = result.scholarship
    return {
        "id": s.id,
        "name": s.name,
        "provider": s.provider,
        "description": s.description,
        "url": s.url,
        "amount_text": s.amount_text,
        "amount_max": s.amount_max,
        "deadline": s.deadline.isoformat() if s.deadline else None,
        "min_gpa": s.min_gpa,
        "education_level": [LEVEL_LABELS.get(l, l) for l in s.education_level],
        "fields_of_study": s.fields_of_study,
        "score": round(result.score, 4),
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/search")
def search(
    q: str = "",
    gpa: Optional[float] = Query(None, ge=0, le=5),
    level: Optional[str] = None,
    major: Optional[str] = None,
    min_amount: Optional[float] = Query(None, ge=0),
    hide_expired: bool = True,
    sort: str = "relevance",
    top_k: int = Query(12, ge=1, le=150),
):
    profile = StudentProfile(
        gpa=gpa,
        education_level=level or None,
        field_of_study=(major or "").strip() or None,
        min_amount=min_amount,
        exclude_expired=hide_expired,
    )
    if sort not in ("relevance", "deadline", "amount"):
        sort = "relevance"
    results = searcher.search(q, profile=profile, top_k=top_k, sort_by=sort)
    return {"query": q, "count": len(results), "results": [to_json(r) for r in results]}
