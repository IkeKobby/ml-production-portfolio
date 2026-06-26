# Project Plan — Predictive ML Service

## Phase 1: Baseline Model — DONE (v0.2)
- [x] Synthetic dataset generator (2000 rows)
- [x] Complete preprocessing and feature engineering
- [x] Train logistic regression + random forest baselines
- [x] Unit tests for metrics and validation

## Phase 2: Production API — IN PROGRESS
- [x] Load trained model in `PredictionService`
- [ ] Harden request validation against feature schema
- [x] Integration tests for all endpoints
- [ ] Docker image and health checks

## Phase 3: Model Registry
- [ ] MLflow experiment tracking
- [ ] Register and version models
- [ ] Stage transitions (Staging → Production)
- [x] `GET /model_info` with version metadata

## Phase 4: Monitoring — STARTED
- [x] Lightweight drift reports (row count, missingness, mean shift)
- [ ] Evidently drift reports
- [ ] Scheduled monitoring script (cron / GitHub Actions)
- [ ] Alert integration (Slack/email)
- [ ] Prediction logging for offline evaluation

## Phase 5: Retraining Pipeline
- [ ] Automated retrain on drift or schedule
- [ ] Champion/challenger comparison gates
- [ ] Connect to agentic MLOps assistant (Project 03)

## Phase 6: Deployment
- [ ] docker-compose integration with MLflow + PostgreSQL
- [ ] CI/CD: lint, test, train, evaluate on PR
- [ ] Cloud deployment (optional)

## Phase 7: Resume-Ready Polish
- [x] Complete MODEL_CARD.md and DATA_CARD.md with real metrics
- [ ] Demo script and architecture diagram
- [ ] Document latency benchmarks and subgroup fairness analysis
