# Changelog

All notable changes to the Agentic MLOps Assistant are documented here.

---

## [Unreleased]

### Planned
- LLM-powered report summarization (OpenAI-compatible API)
- MLflow run loader tool
- GitHub PR integration for human approval workflow
- Agent decision quality evaluation against expert labels

---

## [0.1.0] - 2026-06-19

### Added
- FastAPI endpoints: `/analyze_model_report`, `/analyze_drift_report`, `/recommend_action`, `/generate_model_release_note`
- Rule-based policy engine for promote / retrain / rollback / investigate decisions
- Artifact parsers for evaluation and drift JSON reports
- Tool registry skeleton for future LLM tool-calling
- Human-in-the-loop safety defaults (`require_human_approval: true`)
- JSONL decision audit trail under `reports/monitoring_reports/decisions/`
- LLM prompt templates (ready for Phase 4 integration)
- Example monitoring report inputs and agent recommendation outputs

### Notes
- Current agent uses deterministic policies; LLM reasoning is a planned extension
- All deployment actions require human approval by default

[Unreleased]: https://github.com/yourusername/ml-production-portfolio/compare/v0.1.0-mlops-agent...HEAD
[0.1.0]: https://github.com/yourusername/ml-production-portfolio/releases/tag/v0.1.0-mlops-agent
