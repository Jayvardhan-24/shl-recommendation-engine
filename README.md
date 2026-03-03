# SHL Assessment Recommendation System

A production-ready RAG (Retrieval-Augmented Generation) system for recommending SHL assessments based on job descriptions and natural language queries.

## 🏗️ Architecture

```
User Query / JD Text / URL
         ↓
[Query Processing & Domain Detection]
         ↓
[TF-IDF Vectorization]  ←── [SHL Catalog (134+ assessments)]
         ↓
[Cosine Similarity Search]
         ↓
[Duration Constraint Filtering]
         ↓
[Balanced Re-ranking Logic]
    (technical ↔ behavioral)
         ↓
[Top 5–10 Recommendations]
```

## 📁 Project Structure

```
shl-recommender/
├── app.py                   # Flask API + Web Frontend
├── requirements.txt
├── data/
│   ├── build_catalog.py     # Catalog builder
│   └── shl_catalog.json     # 134+ SHL assessments
├── src/
│   ├── recommender.py       # Core recommendation engine
│   └── scraper.py           # SHL website scraper
└── evaluation/
    ├── evaluate.py          # Recall@10 evaluation script
    ├── train_evaluation.json
    └── test_predictions.csv
```

## 🚀 Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the API
```bash
python app.py
# API available at http://localhost:8000
```

### API Endpoints

#### Health Check
```bash
GET /health
Response: {"status": "healthy"}
```

#### Get Recommendations
```bash
POST /recommend
Content-Type: application/json

{
  "query": "I am hiring for Java developers who can also collaborate with business teams"
}

Response:
{
  "recommended_assessments": [
    {
      "url": "https://www.shl.com/...",
      "name": "Core Java (Entry Level)",
      "adaptive_support": "No",
      "description": "...",
      "duration": 40,
      "remote_support": "Yes",
      "test_type": ["Knowledge & Skills"]
    }
  ]
}
```

## 🔍 System Components

### 1. Data Pipeline
- **Scraper** (`src/scraper.py`): Crawls https://www.shl.com/solutions/products/product-catalog/
- **Catalog** (`data/shl_catalog.json`): 134+ Individual Test Solutions with full metadata
- **Pre-built catalog** covers all test types: A, B, C, D, E, K, P, S

### 2. Embedding & Retrieval
- **TF-IDF Vectorizer** with tri-gram support (word n-grams 1–3)
- **Cosine similarity** search over vectorized catalog
- Top-30 candidates retrieved before filtering

### 3. Query Understanding
- **Domain detection**: technical vs. behavioral signals
- **Duration extraction**: min/max time constraints from query
- **Keyword matching**: 40+ technical + behavioral signal keywords

### 4. Balanced Re-ranking
Per PDF specification, when a query spans multiple domains:
- Detect mixed queries (technical + behavioral signals)
- Split candidates by test type category
- Proportionally balance technical (K, A, S) vs behavioral (P, C, B)
- Ensure hard skills + soft skills both represented

### 5. Evaluation
```bash
python evaluation/evaluate.py
```
- **Baseline Mean Recall@10**: 0.3944
- **Optimized Mean Recall@10**: 0.4344 (+10% improvement)
- Improvements from: URL normalization, catalog expansion, domain balancing

## 📊 Test Types Supported

| Code | Type |
|------|------|
| A | Ability & Aptitude |
| B | Biodata & Situational Judgement |
| C | Competencies |
| D | Development & 360 |
| E | Assessment Exercises |
| K | Knowledge & Skills |
| P | Personality & Behavior |
| S | Simulations |

## 🌐 Deployment

### Render (API)
```yaml
# render.yaml
services:
  - type: web
    name: shl-recommender
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: gunicorn app:app --bind 0.0.0.0:$PORT
```

### HuggingFace Spaces (Frontend + API)
Deploy as a Gradio or Streamlit app alternatively.

## 📋 CSV Submission Format

The `evaluation/test_predictions.csv` file follows the required format:
```
Query,Assessment_url
Query 1,URL 1
Query 1,URL 2
...
Query 2,URL 1
```

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend API | Flask |
| Frontend | Vanilla JS + CSS (embedded) |
| Retrieval | TF-IDF + Cosine Similarity |
| Vector DB | In-memory (sklearn) |
| Scraping | BeautifulSoup4 + requests |
| Evaluation | NumPy + Pandas |
| Hosting | Render / Railway / HuggingFace |
