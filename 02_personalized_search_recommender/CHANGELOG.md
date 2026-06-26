# Changelog

All notable changes to the Personalized Search & Recommender are documented here.

---

## [Unreleased]

### Planned
- sentence-transformers embedding integration
- FAISS / Qdrant vector index persistence
- PostgreSQL item catalog and feedback store
- Learning-to-rank model experiments via MLflow
- Offline evaluation suite with NDCG@K benchmarks

---

## [0.1.0] - 2026-06-19

### Added
- FastAPI endpoints: `/search`, `/recommend`, `/feedback`, `/user_profile`, `/item`
- Hybrid retrieval (keyword + vector) with configurable fusion weights
- Content-based recommendation with user profile personalization
- Cold-start fallback via catalog popularity and item metadata
- In-memory feedback store and user profile management
- Evaluation module skeleton (Precision@K, Recall@K, NDCG placeholders)
- Sample item catalog and example API payloads
- Model card, data card, architecture documentation

### Notes
- Embeddings use deterministic hash-based vectors for scaffold testing
- Replace with real sentence-transformers in Phase 2

[Unreleased]: https://github.com/yourusername/ml-production-portfolio/compare/v0.1.0-recommender...HEAD
[0.1.0]: https://github.com/yourusername/ml-production-portfolio/releases/tag/v0.1.0-recommender
