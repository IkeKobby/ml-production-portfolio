# Project Plan — Predictive ML Service

## Phase 1: Baseline Model
- [ ] Add real dataset (or expand sample data)
- [ ] Complete preprocessing and feature engineering
- [ ] Train logistic regression baseline
- [ ] Unit tests for metrics and validation

## Phase 2: Production API
- [ ] Load trained model in `PredictionService`
- [ ] Harden request validation against feature schema
- [ ] Integration tests for all endpoints
- [ ] Docker image and health checks

## Phase 3: Model Registry
- [ ] MLflow experiment tracking
- [ ] Register and version models
- [ ] Stage transitions (Staging → Production)
- [ ] `GET /model_info` with version metadata

## Phase 4: Monitoring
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
- [ ] Complete MODEL_CARD.md and DATA_CARD.md with real metrics
- [ ] Demo script and architecture diagram
- [ ] Document latency benchmarks and subgroup fairness analysis
