# Predictive ML Service

Production-style **tabular predictive modeling service** for supervised binary classification. Default domain: **customer churn prediction** — swappable to healthcare ops, loan default, or student success via configuration.

[![CI](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml)

---

## Problem Statement

Organizations rely on structured customer data to predict outcomes like churn, default, or attrition. Notebook experiments do not translate to production without validated pipelines, serving infrastructure, drift monitoring, and retraining workflows. This project demonstrates how to build and maintain a tabular ML system end-to-end.

## Business / Product Motivation

Customer churn directly impacts recurring revenue. A production churn model enables:

- **Targeted retention campaigns** for high-risk customers
- **Proactive outreach** before contract renewal windows
- **Resource allocation** for customer success teams based on predicted probability

The service is designed so the domain can be swapped (telecom, SaaS, subscription retail) without rewriting core pipeline code.

---

## ML Task Definition

| Field | Value |
|---|---|
| **Task type** | Binary classification |
| **Target** | `churn` (0 = retained, 1 = churned) |
| **Features** | Numeric (`tenure`, `monthly_charges`, `total_charges`) + categorical (`contract_type`, `internet_service`, `payment_method`) |
| **Output** | Class label + probability score |
| **Decision threshold** | Configurable (default 0.5) |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client
        API_CLIENT[API Client / Batch Job]
    end

    subgraph Serving["app/ — FastAPI"]
        HEALTH[/health]
        PREDICT[/predict]
        BATCH[/batch_predict]
        INFO[/model_info]
        PS[PredictionService]
    end

    subgraph ML["src/ — ML Pipelines"]
        DATA[data: ingest, validate, preprocess]
        FEAT[features: build_features]
        TRAIN[training: train, tune, registry]
        EVAL[evaluation: metrics, reports]
        INF[inference: Predictor]
        MON[monitoring: drift, performance]
    end

    subgraph Artifacts
        MODEL[(models/champion/)]
        REPORTS[(reports/)]
        CONFIG[(configs/)]
    end

    API_CLIENT --> HEALTH & PREDICT & BATCH & INFO
    PREDICT & BATCH --> PS --> INF --> MODEL
    DATA --> FEAT --> TRAIN --> MODEL
    TRAIN --> EVAL --> REPORTS
    MON --> REPORTS
```

Full design details: [ARCHITECTURE.md](./ARCHITECTURE.md)

---

## Data Flow

```
Raw CSV (data/sample/)
    → validate (schema, missingness, target check)
    → preprocess (impute, encode, scale)
    → feature engineering (charges_per_tenure, avg_monthly_spend)
    → train/validation split
    → sklearn Pipeline (preprocessor + classifier)
    → model artifact (models/champion/model.joblib)
    → FastAPI inference (POST /predict)
    → monitoring reports (drift, performance)
```

See [DATA_CARD.md](./DATA_CARD.md) for schema and quality checks.

---

## Model Lifecycle

| Stage | Component | Status |
|---|---|---|
| **Ingestion** | `scripts/run_ingestion.py` | Implemented |
| **Training** | `scripts/run_training.py` | Baseline logistic regression |
| **Evaluation** | `scripts/run_evaluation.py` | ROC-AUC, F1, subgroup metrics |
| **Registry** | `src/training/registry.py` | MLflow placeholder |
| **Serving** | FastAPI + Docker | Implemented |
| **Monitoring** | `scripts/run_monitoring.py` | Drift + performance skeleton |
| **Retraining** | Scheduled / drift-triggered | Planned |

Model documentation: [MODEL_CARD.md](./MODEL_CARD.md)

---

## Evaluation Strategy

**Offline metrics** (validation set):

- Primary: ROC-AUC, F1
- Secondary: precision, recall, accuracy
- Calibration: Expected Calibration Error (ECE)
- Fairness: subgroup performance by `contract_type`

**Production evaluation** (when labels available):

- Rolling ROC-AUC over 30-day windows
- Score distribution stability
- Champion vs challenger comparison before promotion

Run evaluation:

```bash
python scripts/run_evaluation.py
```

---

## Monitoring Strategy

| Signal | Method | Frequency |
|---|---|---|
| Data drift | PSI / distribution comparison vs reference | Weekly |
| Prediction drift | Score distribution shift | Weekly |
| Missingness | Feature null rate thresholds | Daily |
| Performance | Rolling metrics when labels arrive | Monthly |
| Alerts | Log-based (extend to Slack/email) | On threshold breach |

Configuration: `configs/default.yaml` → `monitoring` section.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service health check |
| POST | `/predict` | Single-record inference |
| POST | `/batch_predict` | Batch inference (max 1000 records) |
| GET | `/model_info` | Model metadata and feature schema |

### Example: Single Prediction

**Request** — see [examples/predict_request.json](./examples/predict_request.json):

```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d @examples/predict_request.json
```

**Response** — see [examples/predict_response.json](./examples/predict_response.json):

```json
{
  "prediction": 1,
  "probability": 0.734,
  "label": "churn",
  "mock": false
}
```

Interactive docs: `http://localhost:8001/docs`

---

## Setup Instructions

```bash
cd 01_predictive_ml_service
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# Optional: train a model
python scripts/run_ingestion.py
python scripts/run_training.py
python scripts/run_evaluation.py

# Start API
uvicorn app.main:app --reload --port 8001
```

### Docker

```bash
docker build -t predictive-ml-service .
docker run -p 8001:8000 predictive-ml-service
```

### Testing

```bash
pytest tests/ -v
```

---

## Project Structure

```
01_predictive_ml_service/
├── app/                  # FastAPI application
│   ├── api/              # Route handlers
│   ├── schemas/          # Pydantic request/response models
│   └── services/         # PredictionService
├── src/                  # ML pipelines
│   ├── data/             # Ingestion, validation, preprocessing
│   ├── features/         # Feature engineering
│   ├── training/         # Train, tune, registry
│   ├── evaluation/       # Metrics and reports
│   ├── inference/        # Predictor class
│   └── monitoring/       # Drift and performance
├── configs/              # YAML configuration
├── scripts/              # CLI entry points
├── tests/                # Unit and integration tests
├── examples/             # Sample API payloads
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
| 1 | Baseline pipeline + FastAPI serving | Done |
| 2 | MLflow registry + full evaluation reports | Planned |
| 3 | Evidently drift dashboards | Planned |
| 4 | Automated retraining on drift trigger | Planned |
| 5 | Prediction logging + champion/challenger | Planned |

Track progress in [CHANGELOG.md](./CHANGELOG.md) and [PROJECT_PLAN.md](./PROJECT_PLAN.md).

---

## Resume Bullet Draft

> Designed and implemented a production-style tabular ML service for customer churn prediction with modular data validation, feature engineering, and sklearn training pipelines; deployed real-time and batch inference via FastAPI with Docker, drift monitoring hooks, and CI/CD — demonstrating end-to-end MLOps from training through serving and observability.

Customize with your metrics in [RESUME_BULLETS.md](../RESUME_BULLETS.md).

---

## Related Documentation

- [MODEL_CARD.md](./MODEL_CARD.md) — model details, intended use, ethical considerations
- [DATA_CARD.md](./DATA_CARD.md) — dataset schema and quality checks
- [ARCHITECTURE.md](./ARCHITECTURE.md) — system design and deployment topology
- [CHANGELOG.md](./CHANGELOG.md) — version history and ongoing maintenance
