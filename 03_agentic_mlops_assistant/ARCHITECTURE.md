# Architecture — Agentic MLOps Assistant

```mermaid
flowchart TB
    API[FastAPI] --> SVC[AgentService]
    SVC --> AGENT[MLOpsAgent]
    AGENT --> TOOLS[ToolRegistry]
    AGENT --> POLICIES[Policy Engine]
    AGENT --> LOG[Decision Logger]
    TOOLS --> PARSERS[Artifact Parsers]
    TOOLS --> MLFLOW[MLflow Loader]
    PARSERS --> REPORTS[(Reports)]
    POLICIES --> DECISION[Promote / Retrain / Investigate]
    DECISION --> HITL[Human Approval]
```

## Key Modules

| Path | Role |
|---|---|
| `src/agents/mlops_agent.py` | Orchestration |
| `src/agents/tools.py` | Tool registry |
| `src/agents/policies.py` | Rule-based decisions |
| `src/agents/prompts.py` | LLM prompt templates |
| `src/artifacts/` | Report parsers and loaders |
| `app/services/agent_service.py` | API service layer |

## Human-in-the-Loop

Every recommendation includes `requires_human_approval`. Connect to approval UI or GitHub PR checks in future phases.

---

## Data Flow

```
POST /recommend_action { model_metrics, drift_report }
    → evaluate_model_policy(metrics) → model_decision
    → evaluate_drift_policy(drift) → drift_decision
    → combine (drift overrides promotion) → final action
    → _log_decision() → JSONL audit file
    → response with requires_human_approval
```

---

## Integration with Project 01

Project 01 generates evaluation reports (`scripts/run_evaluation.py`) and drift reports (`scripts/run_monitoring.py`). Feed these JSON artifacts directly to Project 03's `/recommend_action` endpoint. See `examples/monitoring_report_input.json`.
