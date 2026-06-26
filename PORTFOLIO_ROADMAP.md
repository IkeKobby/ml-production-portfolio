# Portfolio Roadmap — 12 Weeks

A structured plan to build, improve, monitor, and maintain all three production ML projects. Adjust pacing based on your schedule; each week has a primary focus and stretch goals.

---

## Weeks 1–4: Foundations & Baselines

### Week 1 — Environment & Project 01 Baseline
- [ ] Set up dev environment (`make setup`, pre-commit hooks optional)
- [ ] Add sample tabular dataset to `01_predictive_ml_service/data/sample/`
- [ ] Implement data validation and preprocessing for churn (or chosen domain)
- [ ] Train baseline logistic regression; log metrics to console
- [ ] Write first unit tests for data validation and metrics
- **Stretch:** Wire MLflow local tracking

### Week 2 — Project 01 Production API
- [ ] Implement real `PredictionService` with loaded sklearn model
- [ ] Complete `POST /predict` and `POST /batch_predict` endpoints
- [ ] Add integration tests for API
- [ ] Dockerize predictive service; verify `docker compose --profile predictive up`
- **Stretch:** Add `GET /model_info` with feature schema

### Week 3 — Project 02 Metadata & Keyword Search
- [ ] Define item schema (papers, jobs, repos, courses, CFPs)
- [ ] Ingest sample item metadata JSON/CSV into `data/sample/`
- [ ] Implement keyword search baseline (BM25 or TF-IDF)
- [ ] Expose `POST /search` endpoint
- **Stretch:** PostgreSQL item catalog

### Week 4 — Project 02 Vector Retrieval
- [ ] Generate embeddings for sample items (sentence-transformers)
- [ ] Build FAISS or Qdrant vector index
- [ ] Implement hybrid retrieval (keyword + vector)
- [ ] Offline evaluation: Precision@K, Recall@K on held-out queries
- **Stretch:** `POST /recommend` with content-based fallback

---

## Weeks 5–8: MLOps, Personalization & Agent Baseline

### Week 5 — Project 01 Model Registry & Evaluation
- [ ] Integrate MLflow model registry (train → register → promote)
- [ ] Implement full evaluation suite: ROC-AUC, F1, calibration, subgroup metrics
- [ ] Generate evaluation report PDF/HTML in `reports/model_reports/`
- [ ] Compare XGBoost vs LightGBM vs logistic regression
- **Stretch:** Hyperparameter tuning with `tune.py`

### Week 6 — Project 01 Monitoring
- [ ] Implement reference vs current drift checks (Evidently or custom)
- [ ] Add prediction drift and missingness monitoring
- [ ] Create monitoring report script (`scripts/run_monitoring.py`)
- [ ] Schedule weekly monitoring job (GitHub Actions cron)
- **Stretch:** Performance degradation alerts

### Week 7 — Project 02 Ranking & Personalization
- [ ] Implement ranking layer (heuristic or lightweight LTR model)
- [ ] Build user profile representation from feedback history
- [ ] Personalize recommendations using profile + retrieval scores
- [ ] Cold-start strategy for new users and new items
- [ ] Expose `POST /feedback` and `GET /user_profile/{user_id}`
- **Stretch:** NDCG@K offline evaluation

### Week 8 — Project 03 Rule-Based MLOps Assistant
- [ ] Implement report parsers for JSON/HTML evaluation reports
- [ ] Rule-based policy: promote if AUC > threshold and no critical drift
- [ ] Expose `POST /recommend_action` with structured output
- [ ] Decision logging to JSON audit trail
- **Stretch:** Parse sample Evidently drift report

---

## Weeks 9–12: Agents, Deployment & Resume Polish

### Week 9 — Project 03 LLM-Powered Analysis
- [ ] Add prompt templates for model report summarization
- [ ] Implement tool registry (read metrics, read drift, compare models)
- [ ] LLM analysis of evaluation reports with structured JSON output
- [ ] Human-in-the-loop approval placeholder workflow
- **Stretch:** `POST /generate_model_release_note`

### Week 10 — Project 01 Retraining Pipeline
- [ ] Automated retraining script triggered by drift or schedule
- [ ] Champion/challenger comparison before promotion
- [ ] GitHub Actions workflow: train → evaluate → register
- [ ] Connect Project 03 agent to recommend retrain vs promote
- **Stretch:** Shadow deployment pattern documentation

### Week 11 — Cross-Project Deployment & Observability
- [ ] Enable shared `docker-compose` stack (PostgreSQL, MLflow, Qdrant)
- [ ] Add structured logging and request tracing across APIs
- [ ] Health checks and readiness probes for all services
- [ ] Project 02: search latency and CTR monitoring placeholders
- [ ] Project 03: agent decision evaluation metrics
- **Stretch:** Prometheus + Grafana dashboards

### Week 12 — Resume-Ready Polish
- [ ] Complete MODEL_CARD.md and DATA_CARD.md for all projects
- [ ] Record demo scripts or short Loom walkthroughs
- [ ] Finalize RESUME_BULLETS.md with your actual metrics
- [ ] README badges (CI status, Python version)
- [ ] Code review pass: type hints, docstrings, test coverage > 70%
- [ ] Publish portfolio link on resume and LinkedIn
- **Stretch:** Deploy one service to cloud (Railway, Fly.io, or AWS)

---

## Ongoing Maintenance (Post Week 12)

| Cadence | Activity |
|---|---|
| Weekly | Run monitoring scripts; review drift reports |
| Bi-weekly | Retrain or refresh embeddings if data changed |
| Monthly | Update dependencies; review agent decision quality |
| Quarterly | Revisit ARCHITECTURE.md; add new model candidates |

---

## Success Criteria

By the end of 12 weeks you should be able to demonstrate:

1. **End-to-end predictive ML** — train, register, serve, monitor, retrain
2. **Search & recommendation** — hybrid retrieval, ranking, personalization, offline metrics
3. **Agentic MLOps** — artifact inspection, actionable recommendations, audit trail
4. **Engineering maturity** — tests, CI, Docker, docs, and clean modular code
