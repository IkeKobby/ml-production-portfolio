# Changelog

All notable changes to the Predictive ML Service are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Planned
- MLflow model registry integration
- Evidently drift dashboards
- Automated retraining on drift trigger
- Prediction logging to PostgreSQL

---

## [0.1.0] - 2026-06-19

### Added
- FastAPI serving layer with `/health`, `/predict`, `/batch_predict`, `/model_info`
- Modular ML pipeline: data ingestion, validation, preprocessing, feature engineering
- Training pipeline with sklearn Pipeline (logistic regression baseline)
- Evaluation module with ROC-AUC, F1, precision, recall, subgroup metrics
- Monitoring skeleton: drift detection, performance tracking, alert hooks
- Docker support and YAML configuration
- Unit tests for data, features, training, and API layers
- Model card, data card, and architecture documentation
- Example request/response payloads under `examples/`

### Notes
- Mock inference fallback when no trained artifact is present
- Sample churn dataset for development and testing

[Unreleased]: https://github.com/yourusername/ml-production-portfolio/compare/v0.1.0-predictive...HEAD
[0.1.0]: https://github.com/yourusername/ml-production-portfolio/releases/tag/v0.1.0-predictive
