# Model Card — MLOps Decision Agent

| Field | Value |
|---|---|
| **System** | Rule-based + LLM-ready MLOps agent |
| **Version** | 0.1.0 |
| **Mode** | rule_based (configurable) |
| **Auto-promote** | Disabled |

## Intended Use

Assist ML engineers reviewing model artifacts. Final deployment decisions remain with humans.

## Safety Boundaries

- No autonomous model promotion
- Drift triggers investigate before promote
- All recommendations require human approval by default

## Evaluation

Track agreement rate between agent recommendations and expert labels via `scripts/run_evaluation.py`.
