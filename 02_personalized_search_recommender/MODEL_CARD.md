# Model Card — Ranking & Retrieval

| Field | Value |
|---|---|
| **System** | Hybrid search + heuristic ranker |
| **Version** | 0.1.0 (scaffold) |
| **Retrieval** | Keyword + dense vector (placeholder embeddings) |
| **Ranking** | Heuristic boost by user item-type preferences |

## Intended Use

Surface relevant AI/ML/DS resources to students. Not for high-stakes decisions.

## Metrics (TODO)

Run `python scripts/run_evaluation.py` after building query sets.

## Monitoring

Search latency p95, CTR, embedding drift, item freshness, recommendation diversity.
