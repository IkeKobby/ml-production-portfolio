# Architecture — Personalized Search & Recommender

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

## Components

| Module | Path | Role |
|---|---|---|
| Ingestion | `src/data/` | Load and validate item catalog |
| Embeddings | `src/features/` | Text → vectors |
| Retrieval | `src/inference/predict.py` | Keyword, vector, hybrid |
| Evaluation | `src/evaluation/` | Precision@K, NDCG, etc. |
| API | `app/` | Search, recommend, feedback |

## Planned Production Stack

FastAPI → PostgreSQL (items, feedback) + Qdrant/pgvector (embeddings) + MLflow (ranking experiments)

---

## Data Flow

```
items.json → ingest → preprocess → build_features (embeddings)
    → VectorIndex.build(item_ids, embeddings)
    → hybrid_search(query) → keyword_score + vector_score → fusion
    → rank_results(candidates, user_profile) → top-K
    → feedback event → update user_profiles
```

---

## Model Lifecycle

| Stage | Script / Module |
|---|---|
| Ingest catalog | `scripts/run_ingestion.py` |
| Build embeddings | `src/features/build_features.py` |
| Train ranker | `scripts/run_training.py` |
| Offline eval | `scripts/run_evaluation.py` |
| Serve | `app/services/recommendation_service.py` |
| Monitor | `scripts/run_monitoring.py` |
