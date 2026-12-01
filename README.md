# Scholarship Searcher — Core Algorithm

CSCE 470 · Rohan Shanbhag, Vasisht Muduganti, Akul Ranjan, Jiwon Kim

A search engine that helps students find scholarships they qualify for. It filters scholarships
by the student's profile (GPA, education level, major, award size, deadline), then ranks them
with a hybrid of BM25 keyword matching and semantic similarity.

## How it works

1. **Preprocessing**: tokenize, remove stopwords, and Porter-stem each scholarship's text.
2. **Metadata filtering**: remove scholarships the student isn't eligible for (GPA too low,
   wrong education level or major, award too small, deadline passed).
3. **BM25 ranking**: Okapi BM25 over an inverted index, implemented from scratch
   (`scholarship_search/bm25.py`), with extra weight on the scholarship name and eligible majors.
4. **Hybrid re-ranking**: combine the BM25 score with a semantic similarity score:
   `score = 0.6 × BM25 + 0.4 × semantic` (both normalized to 0–1).
5. **Sorting**: by relevance (default), deadline, or award amount.

The dataset (`data/scholarships.jsonl`) has 150 scholarships collected from public scholarship
listing sites.

## Environment Setup

### Prerequisites
* Python 3.10+
* Git

### 1. Clone the repository
```
git clone https://github.com/AndyK3/scholarship_searcher.git
cd scholarship_searcher
```

### 2. Create and activate a virtual environment (recommended)
* macOS / Linux:
```
python3 -m venv venv
source venv/bin/activate
```
* Windows:
```
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies
Installs numpy, scikit-learn, nltk, pytest, fastapi and uvicorn from `requirements.txt`:
```
pip install -r requirements.txt
```

## Running the System

`main.py` loads the data, builds the index, and runs sample searches:
```
python main.py
```

### Expected Output
* 150 scholarships are loaded and the BM25 inverted index is built (678 terms)
* `"computer science scholarship for women"` returns Amazon Future Engineer Scholarship,
  Black at Microsoft Scholarship Program, and Society of Women Engineers Scholarship
* `"nursing"` with GPA 3.2 + undergraduate filters returns Nurse Corps Scholarship first
* `"I want to become a doctor serving Native American communities"` returns
  American Indian Medical Scholarship (AIMS) first
* `"engineering"` sorted by award amount lists the largest award first

## Running the Web UI

The frontend is a single page written in HTML, CSS and JavaScript (`static/`), served by a
FastAPI backend (`app.py`) that calls the BM25 + LSA search engine.

```
python -m uvicorn app:app --reload
```

Then open http://127.0.0.1:8000 in a browser. Students can enter a search term and filter by
GPA, education level, major and minimum award amount. Results show the scholarship name,
amount, provider, description, deadline and website link, and can be sorted by relevance,
deadline or award amount.

## Running Automated Tests

We use pytest. From the project root:
```
python -m pytest
```
All 42 tests should pass. To run a specific test file:
```
python -m pytest tests/test_bm25.py
python -m pytest tests/test_filters.py
python -m pytest tests/test_ranker.py
python -m pytest tests/test_text_and_normalize.py
```
