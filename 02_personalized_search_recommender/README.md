# Personalized Search & Recommender

A **personalized discovery engine** for AI/ML/DS students — recommending research papers, jobs, internships, datasets, GitHub repositories, courses, and conference CFPs.

[![CI](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml)

---

## Problem Statement

Students and practitioners struggle to discover relevant AI/ML resources across fragmented sources (arXiv, job boards, GitHub, course platforms). A production recommender must combine search, personalization, ranking, and feedback loops with measurable offline and online quality.

## Business / Product Motivation

A unified discovery platform reduces time-to-resource for learners and job seekers:

- **Search** — find relevant papers, repos, and courses by keyword or semantic query
- **Personalization** — surface items aligned with user interests and history
- **Engagement loops** — feedback (click, save, apply) improves future recommendations
- **Cold-start handling** — new users still receive useful popular/content-based results

This project demonstrates retrieval + ranking + personalization patterns used in production search and recommendation systems.

---

## ML Task Definition

| Component | Task | Approach |
|---|---|---|
| **Retrieval** | Candidate generation from catalog | Hybrid: keyword (TF-IDF) + vector similarity |
| **Ranking** | Re-order candidates by relevance | Heuristic scoring + user profile boost |
| **Personalization** | User-specific recommendations | Profile from interests + feedback history |
| **Evaluation** | Offline quality measurement | Precision@K, Recall@K, NDCG@K, MAP, MRR |

**Users:** AI/ML/DS students, researchers, job seekers  
**Items:** papers, jobs, internships, datasets, repos, courses, CFPs

---

## System Architecture

```mermaid
flowchart LR
    USER[User] --> API[FastAPI]
    API --> SVC[RecommendationService]
    SVC --> KW[Keyword Search]
    SVC --> VEC[Vector Search]
    KW & VEC --> HYB[Hybrid Fusion]
    HYB --> RANK[Ranker]
    RANK --> RESP[Results]
    USER --> FB[Feedback] --> PROFILE[User Profile Store]
    PROFILE --> RANK
```

Full design: [ARCHITECTURE.md](./ARCHITECTURE.md)

---

## Data Flow

```
Item catalog (data/sample/items.json)
    → validate and preprocess metadata
    → build text features and embeddings
    → index in VectorIndex (in-memory)
    → serve via hybrid search (keyword + vector fusion)
    → rank with user profile signals
    → return top-K results
    → feedback events update user profile
```

See [DATA_CARD.md](./DATA_CARD.md) for item schema.

---

## Model Lifecycle

| Stage | Component | Status |
|---|---|---|
| **Catalog ingestion** | `scripts/run_ingestion.py` | Sample JSON catalog |
| **Embedding generation** | `src/features/build_features.py` | Hash-based scaffold vectors |
| **Index build** | `src/inference/predict.py` | In-memory VectorIndex |
| **Ranking experiments** | `scripts/run_training.py` | Placeholder |
| **Offline evaluation** | `scripts/run_evaluation.py` | Precision@K skeleton |
| **Serving** | FastAPI + Docker | Implemented |
| **Monitoring** | `scripts/run_monitoring.py` | Latency + coverage placeholders |

Ranking model documentation: [MODEL_CARD.md](./MODEL_CARD.md)

---

## Evaluation Strategy

**Offline metrics** (held-out query set):

- Retrieval: Precision@K, Recall@K
- Ranking: MAP, MRR, NDCG@K
- System: coverage, diversity, novelty

**Online proxies** (planned):

- Click-through rate (CTR) on recommendations
- Search latency p50/p95
- Feedback rate per session

Run evaluation:

```bash
python scripts/run_evaluation.py
```

---

## Monitoring Strategy

| Signal | Method | Frequency |
|---|---|---|
| Search latency | API response time tracking | Continuous |
| Catalog freshness | Item age and update timestamps | Weekly |
| Embedding drift | Vector distribution shift | Monthly |
| Recommendation diversity | Intra-list type distribution | Weekly |
| Feedback volume | Events per user per week | Weekly |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/search` | Hybrid keyword + vector search |
| POST | `/recommend` | Personalized recommendations |
| POST | `/feedback` | Record user interaction |
| GET | `/user_profile/{user_id}` | User profile and preferences |
| GET | `/item/{item_id}` | Item details |

### Example: Search

**Request** — [examples/search_request.json](./examples/search_request.json):

```bash
curl -X POST http://localhost:8002/search \
  -H "Content-Type: application/json" \
  -d @examples/search_request.json
```

**Response** — [examples/search_response.json](./examples/search_response.json):

```json
{
  "query": "transformer architecture attention mechanism",
  "results": [
    {"item_id": "paper_001", "title": "Attention Is All You Need", "item_type": "paper", "score": 0.94}
  ],
  "count": 5
}
```

### Example: Recommend

**Request** — [examples/recommend_request.json](./examples/recommend_request.json):

```bash
curl -X POST http://localhost:8002/recommend \
  -H "Content-Type: application/json" \
  -d @examples/recommend_request.json
```

**Response** — [examples/recommend_response.json](./examples/recommend_response.json)

Interactive docs: `http://localhost:8002/docs`

---

## Setup Instructions

```bash
cd 02_personalized_search_recommender
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn app.main:app --reload --port 8002
pytest tests/ -v
```

### Docker

```bash
docker build -t personalized-recommender .
docker run -p 8002:8000 personalized-recommender
```

---

## Project Structure

```
02_personalized_search_recommender/
├── app/                  # FastAPI application
├── src/
│   ├── data/             # Catalog ingestion and validation
│   ├── features/         # Text features and embeddings
│   ├── inference/        # Search, retrieval, ranking
│   ├── evaluation/       # Offline metrics
│   └── monitoring/       # Latency and quality tracking
├── configs/
├── scripts/
├── tests/
├── examples/             # Sample search/recommend payloads
├── Dockerfile
├── MODEL_CARD.md
├── DATA_CARD.md
├── ARCHITECTURE.md
└── CHANGELOG.md
```

---

## Development Roadmap

| Phase | Milestone | Status |
|---|---|---|
| 1 | Keyword search + sample catalog + API | Done |
| 2 | sentence-transformers embeddings + FAISS | Planned |
| 3 | PostgreSQL catalog + feedback persistence | Planned |
| 4 | Learning-to-rank via MLflow | Planned |
| 5 | Online CTR monitoring + A/B testing hooks | Planned |

---

## Resume Bullet Draft

> Built a personalized discovery API for AI/ML students combining hybrid retrieval (keyword + vector search), user profile personalization, and feedback loops; implemented FastAPI endpoints for search, recommendations, and offline evaluation with Precision@K and NDCG@K — demonstrating production search/recommendation system design.

See [RESUME_BULLETS.md](../RESUME_BULLETS.md) for role-specific variants.

---

## Related Documentation

- [MODEL_CARD.md](./MODEL_CARD.md) — ranking model and retrieval approach
- [DATA_CARD.md](./DATA_CARD.md) — item catalog schema
- [ARCHITECTURE.md](./ARCHITECTURE.md) — component design
- [CHANGELOG.md](./CHANGELOG.md) — version history
