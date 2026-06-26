# Changelog

All notable changes to the Predictive ML Service are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Planned
- MLflow model registry integration
- Evidently drift dashboards
- Automated retraining on drift trigger
- SHAP explanations for `/predict`
- Class imbalance handling (SMOTE, threshold tuning)

---

## [0.2-predictive-baseline] - 2026-06-26

### Added
- Synthetic churn dataset generator (2000 rows, configurable via `configs/default.yaml`)
- Enhanced validation: duplicate columns, min rows, empty columns, target leakage checks
- Feature engineering: `charges_per_tenure`, `avg_monthly_spend` with `FeatureMetadata`
- Multi-model training: Logistic Regression vs Random Forest, champion selected by ROC-AUC
- Model metadata JSON at `models/champion/metadata.json`
- Structured evaluation JSON reports with confusion matrix and model comparison
- Real inference via saved sklearn pipeline (no mock fallback when model missing — clear 503 error)
- Enhanced monitoring: row counts, missingness shift, numeric mean shift, categorical placeholder
- `pyarrow` dependency for Parquet I/O
- Expanded test suite (34 tests): data, features, training, evaluation, API, services, config

### Changed
- Registry backend default: `local` (was `mlflow` placeholder)
- `POST /predict` response includes `model_name`, `model_version`, `explanation`
- `GET /model_info` returns `training_timestamp` and validation `metrics`

### Baseline Metrics
- Champion: logistic_regression, validation ROC-AUC **0.744**, recall **0.071**

### Notes
- Generated artifacts (`models/`, `data/processed/`, timestamped `reports/`) are gitignored; reproduce via pipeline scripts
- Tests use temporary model artifacts — no committed model required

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
