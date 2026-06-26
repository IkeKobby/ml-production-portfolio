# Architecture — Predictive ML Service

## System Overview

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
    PS --> CONFIG

    DATA --> FEAT --> TRAIN --> MODEL
    TRAIN --> EVAL --> REPORTS
    MON --> REPORTS
```

## Layer Responsibilities

| Layer | Path | Role |
|---|---|---|
| API | `app/` | HTTP interface, request/response schemas |
| Service | `app/services/` | Business logic, model lifecycle |
| Data | `src/data/` | Ingestion, validation, preprocessing |
| Features | `src/features/` | Feature engineering |
| Training | `src/training/` | Train, tune, register |
| Evaluation | `src/evaluation/` | Metrics and reports |
| Inference | `src/inference/` | Batch and online prediction |
| Monitoring | `src/monitoring/` | Drift and performance tracking |

## Configuration

- `configs/default.yaml` — project, data, training, evaluation, monitoring settings
- `.env` — secrets and environment overrides (never committed)

## Deployment Topology (Target)

```
[GitHub Actions] → train/evaluate → [MLflow Registry]
                                         ↓
[Docker Container: FastAPI] ← load champion model
         ↓
[Evidently Monitoring] → [Alerts] → [Retrain Trigger]
                              ↓
              [Project 03 Agent] → promote / retrain decision
```

---

## Data Flow

```
data/sample/*.csv
    → validate_dataset() → preprocess_dataframe() → build_features()
    → train_model() → save_model(models/champion/)
    → Predictor.load() → POST /predict
    → detect_data_drift() / monitor_performance() → reports/
```

## Design Decisions

1. **sklearn Pipeline** — preprocessing bundled with model for consistent train/serve
2. **Mock inference fallback** — API remains runnable without trained artifact
3. **YAML config** — domain swap without code changes
4. **Separate scripts/** — CLI pipelines independent of API process
