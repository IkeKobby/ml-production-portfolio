# Agentic MLOps Assistant

An **agentic AI assistant for ML operations** that inspects experiment outputs, drift reports, model cards, and logs to recommend promote, retrain, rollback, or investigate actions — with human-in-the-loop safety controls.

[![CI](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml)

---

## Problem Statement

ML teams spend significant time manually reviewing MLflow runs, evaluation reports, Evidently drift summaries, and model cards before deployment decisions. An agentic assistant can accelerate this workflow while maintaining auditability, policy guardrails, and human approval gates.

## Business / Product Motivation

Model promotion decisions carry production risk. This assistant helps teams:

- **Reduce review latency** by parsing artifacts and surfacing key signals
- **Standardize decisions** with policy-based promote/retrain/rollback rules
- **Maintain audit trails** via JSONL decision logs for compliance
- **Prevent unsafe deployments** with human-in-the-loop approval by default

This is **not a generic chatbot** — it is grounded in structured ML artifacts with deterministic policy guardrails.

---

## ML Task Definition

| Component | Task | Approach |
|---|---|---|
| **Report analysis** | Extract metrics from evaluation JSON | Rule-based parser + LLM summary (planned) |
| **Drift assessment** | Classify drift severity | PSI thresholds + policy engine |
| **Action recommendation** | Promote / retrain / rollback / investigate | Combined model + drift policy |
| **Release notes** | Human-readable deployment summary | Template-based generation |

**Inputs:** evaluation reports, drift reports, model cards, MLflow metrics  
**Outputs:** structured recommendations with confidence, rationale, and approval flags

---

## System Architecture

```mermaid
flowchart TB
    API[FastAPI] --> SVC[AgentService]
    SVC --> AGENT[MLOpsAgent]
    AGENT --> TOOLS[ToolRegistry]
    AGENT --> POLICIES[Policy Engine]
    AGENT --> LOG[Decision Logger]
    TOOLS --> PARSERS[Artifact Parsers]
    PARSERS --> REPORTS[(Reports)]
    POLICIES --> DECISION[Promote / Retrain / Investigate]
    DECISION --> HITL[Human Approval]
```

Full design: [ARCHITECTURE.md](./ARCHITECTURE.md)

---

## Data Flow

```
Monitoring report (JSON)
    → AgentService receives via API
    → MLOpsAgent parses evaluation + drift artifacts
    → Policy engine evaluates thresholds (ROC-AUC, PSI, drift flags)
    → Combined recommendation (drift takes precedence over promotion)
    → Decision logged to JSONL audit trail
    → Response returned with requires_human_approval: true
    → Human approves/rejects before any deployment action
```

Cross-project integration: consumes reports from [Project 01](../01_predictive_ml_service/) evaluation and monitoring pipelines.

---

## Model Lifecycle (Agent)

| Stage | Component | Status |
|---|---|---|
| **Artifact parsing** | `src/artifacts/parsers.py` | JSON evaluation + drift |
| **Policy engine** | `src/agents/policies.py` | Rule-based decisions |
| **Tool registry** | `src/agents/tools.py` | Scaffold for LLM tools |
| **LLM prompts** | `src/agents/prompts.py` | Templates ready |
| **Decision logging** | `src/agents/mlops_agent.py` | JSONL audit trail |
| **Human approval** | Config flag | Default: required |
| **LLM integration** | OpenAI-compatible API | Planned |

Agent documentation: [MODEL_CARD.md](./MODEL_CARD.md)

---

## Evaluation Strategy

**Agent decision quality** (planned):

- Compare agent recommendations against expert-labeled decisions
- Track agreement rate on promote vs investigate
- Measure false promotion rate (critical safety metric)

**Policy evaluation**:

- Unit tests for threshold boundary cases
- Regression tests with example reports in `examples/`

Run evaluation:

```bash
python scripts/run_evaluation.py
pytest tests/ -v
```

---

## Monitoring Strategy

| Signal | Method | Frequency |
|---|---|---|
| Decision distribution | Count promote/retrain/investigate per week | Weekly |
| Policy override rate | Human rejections vs agent recommendations | Monthly |
| Parse failures | Invalid report format errors | Continuous |
| Approval latency | Time from recommendation to human action | Weekly |

Decision logs: `reports/monitoring_reports/decisions/decision_YYYYMMDD.jsonl`

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/analyze_model_report` | Parse and analyze evaluation report |
| POST | `/analyze_drift_report` | Parse and analyze drift report |
| POST | `/recommend_action` | Combined promote/retrain/rollback recommendation |
| POST | `/generate_model_release_note` | Human-readable release note |

### Example: Recommend Action

**Input** — [examples/monitoring_report_input.json](./examples/monitoring_report_input.json):

```bash
curl -X POST http://localhost:8003/recommend_action \
  -H "Content-Type: application/json" \
  -d @examples/monitoring_report_input.json
```

**Output** — [examples/agent_recommendation_output.json](./examples/agent_recommendation_output.json):

```json
{
  "action": "promote",
  "rationale": "ROC-AUC 0.8200 meets threshold 0.75; no data drift detected",
  "requires_human_approval": true,
  "confidence": 0.8,
  "model_decision": "promote",
  "drift_decision": "no_action",
  "production_risk_summary": "No critical risks identified"
}
```

### Example: Drift Alert Input

See [examples/drift_report_input.json](./examples/drift_report_input.json) for a critical drift scenario that triggers `investigate`.

Interactive docs: `http://localhost:8003/docs`

---

## Setup Instructions

```bash
cd 03_agentic_mlops_assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn app.main:app --reload --port 8003
pytest tests/ -v
```

### Docker

```bash
docker build -t agentic-mlops-assistant .
docker run -p 8003:8000 agentic-mlops-assistant
```

---

## Production Safety

| Control | Default | Config key |
|---|---|---|
| Human approval required | `true` | `agent.require_human_approval` |
| Auto-promote disabled | `true` | `agent.auto_promote: false` |
| Audit trail | JSONL per day | `logging.decision_log_dir` |
| Drift precedence | Drift overrides promotion | Policy engine |

---

## Project Structure

```
03_agentic_mlops_assistant/
├── app/                  # FastAPI application
├── src/
│   ├── agents/           # MLOpsAgent, policies, tools, prompts
│   ├── artifacts/        # Report parsers and loaders
│   ├── evaluation/       # Agent decision quality metrics
│   └── monitoring/       # Decision tracking
├── configs/
├── scripts/
├── tests/
├── examples/             # Sample monitoring inputs and agent outputs
├── reports/              # Decision audit logs (gitignored)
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
| 1 | Rule-based policies + report parsers + API | Done |
| 2 | LLM-powered report summarization | Planned |
| 3 | MLflow run loader tool | Planned |
| 4 | GitHub PR approval workflow | Planned |
| 5 | Agent evaluation against expert labels | Planned |

---

## Resume Bullet Draft

> Developed an agentic MLOps assistant that inspects model evaluation and drift reports to recommend promote, retrain, or rollback actions with deterministic policy guardrails, JSONL audit trails, and human-in-the-loop approval — demonstrating production-safe AI agent design for ML lifecycle management.

See [RESUME_BULLETS.md](../RESUME_BULLETS.md) for role-specific variants.

---

## Related Documentation

- [MODEL_CARD.md](./MODEL_CARD.md) — agent capabilities and safety boundaries
- [DATA_CARD.md](./DATA_CARD.md) — artifact formats and schemas
- [ARCHITECTURE.md](./ARCHITECTURE.md) — agent orchestration design
- [CHANGELOG.md](./CHANGELOG.md) — version history
