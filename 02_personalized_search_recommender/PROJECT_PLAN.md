# Project Plan — Personalized Search & Recommender

1. **Metadata ingestion** — item catalog schema, validation, sample data
2. **Keyword search baseline** — TF/BM25 retrieval, `/search` endpoint
3. **Vector retrieval** — embeddings, FAISS/Qdrant index
4. **Hybrid retrieval** — weighted keyword + vector fusion
5. **Ranking model** — heuristic → learning-to-rank
6. **Personalization** — user wants profile, cold-start strategy
7. **Feedback loop** — store events, update profiles
8. **Monitoring** — latency, CTR, embedding drift, diversity
9. **Deployment** — Docker, PostgreSQL, vector DB
10. **Resume-ready polish** — offline metrics, demo, docs
