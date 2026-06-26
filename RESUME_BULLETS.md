# Resume Bullet Drafts

Polished bullets organized by **role type**. Replace placeholder metrics (`X%`, `N ms`) with your actual numbers as you iterate.

---

## Portfolio Summary (All Roles)

Use this as a one-line portfolio headline or LinkedIn summary:

> Built and maintained three production-style ML systems — a predictive tabular ML service, a personalized search/recommendation engine, and an agentic MLOps assistant — demonstrating end-to-end ability to train, evaluate, monitor, deploy, and continuously improve ML systems with FastAPI, Docker, CI/CD, and human-in-the-loop safety controls.

---

## ML Engineer

### Project 1 — Predictive ML Service
- Designed and implemented a production-style tabular ML service with modular data validation, feature engineering, and sklearn training pipelines; deployed real-time and batch inference via FastAPI with Docker and drift monitoring hooks
- Built automated evaluation reporting (ROC-AUC, F1, subgroup metrics) and monitoring skeleton for data drift, prediction drift, and performance degradation
- Architected end-to-end MLOps workflow: ingestion → training → evaluation → serving → monitoring with YAML configuration and CI/CD via GitHub Actions

### Project 2 — Search & Recommender
- Built a hybrid search and recommendation API combining keyword retrieval with vector similarity, user profile personalization, and feedback loops for AI/ML resource discovery
- Implemented FastAPI endpoints for search, recommendations, and offline evaluation with Precision@K and NDCG@K metrics

### Project 3 — Agentic MLOps
- Integrated an agentic MLOps assistant that consumes evaluation and drift reports to recommend promote/retrain/rollback actions with policy guardrails and JSONL audit trails

### Cross-Project
- Maintained a three-project ML portfolio with shared conventions (modular Python, type hints, pytest, ruff, Docker) and weekly maintenance cadence documented in CHANGELOG and GitHub Issues

---

## Data Scientist

### Project 1 — Predictive ML Service
- Developed a customer churn prediction pipeline with feature engineering, cross-validated model selection (logistic regression, random forest, gradient boosting), and production-relevant evaluation including calibration and subgroup analysis
- Produced model cards and data cards documenting intended use, ethical considerations, and dataset limitations for stakeholder review

### Project 2 — Search & Recommender
- Designed offline evaluation framework for a personalized recommender tracking Precision@K, Recall@K, MAP, MRR, and NDCG@K with coverage and diversity metrics
- Built content-based and hybrid retrieval baselines with cold-start fallback strategies for new users and items

### Project 3 — Agentic MLOps
- Created structured report parsers for model evaluation and drift artifacts, enabling automated summarization of key metrics for deployment decisions

### Cross-Project
- Demonstrated ability to translate business problems (retention, discovery, model lifecycle) into measurable ML tasks with documented evaluation strategies

---

## Applied Scientist

### Project 1 — Predictive ML Service
- Formulated churn prediction as a binary classification task with threshold tuning, calibration analysis, and fairness-aware subgroup evaluation across contract types
- Compared model candidates (logistic regression, tree ensembles) with champion/challenger evaluation framework before production promotion

### Project 2 — Search & Recommender
- Designed hybrid retrieval architecture fusing keyword (TF-IDF) and dense vector search with learning-to-rank re-ranking layer for personalized AI/ML resource discovery
- Implemented feedback-driven personalization updating user profiles from click, save, and apply events

### Project 3 — Agentic MLOps
- Applied policy-based decision framework combining model performance thresholds and drift severity signals for production-safe model lifecycle recommendations

### Cross-Project
- Connected predictive modeling, information retrieval, and operational ML into a cohesive portfolio demonstrating applied research-to-production translation

---

## MLOps Engineer

### Project 1 — Predictive ML Service
- Built containerized ML serving infrastructure with FastAPI, Docker, GitHub Actions CI (lint, format, tests, import checks), and monitoring hooks for drift and performance degradation
- Designed retraining pipeline skeleton with MLflow registry integration placeholders and champion/challenger promotion workflow

### Project 2 — Search & Recommender
- Containerized recommendation API with configurable retrieval weights, health checks, and monitoring placeholders for search latency and catalog freshness

### Project 3 — Agentic MLOps
- Implemented agentic MLOps assistant with human-in-the-loop approval (`require_human_approval: true`), JSONL decision audit trail, and policy engine preventing autonomous deployments
- Created GitHub issue templates for monitoring alerts, model improvements, and documentation tasks to support ongoing operational maintenance

### Cross-Project
- Established portfolio-wide maintenance plan: weekly commits, monthly model evaluation, quarterly retraining experiments, and release tagging documented in `docs/maintenance_plan.md`

---

## AI Engineer / Agentic AI Engineer

### Project 3 — Agentic MLOps (Primary)
- Architected a production-safe agentic MLOps copilot with tool-calling architecture, deterministic policy guardrails, and human-in-the-loop approval for model promote/rollback/retrain decisions
- Built artifact parsers for evaluation and drift reports with structured JSON outputs, LLM prompt templates, and JSONL audit trail for full decision traceability
- Designed agent safety boundaries: no autonomous deployments, drift takes precedence over promotion, all recommendations require human approval

### Project 1 — Predictive ML Service
- Exposed model evaluation and drift reports as structured inputs for downstream agent consumption, demonstrating ML system → agent integration pattern

### Project 2 — Search & Recommender
- Built retrieval-augmented recommendation patterns (hybrid search, vector index, user context) applicable to RAG and agent tool-use architectures

### Cross-Project
- Demonstrated agentic AI applied to real MLOps workflows — not a generic chatbot, but a grounded assistant inspecting actual ML artifacts with policy constraints

---

## Beginner → Advanced Progression

Use these when calibrating bullets to your experience level.

### Beginner
- Built FastAPI ML services with modular Python pipelines, Docker, and pytest
- Implemented data validation, feature engineering, and basic evaluation metrics
- Created documentation (README, model card, architecture doc) for three ML projects

### Intermediate
- Designed production ML scaffolds with CI/CD, monitoring hooks, hybrid search, and agentic MLOps with human-in-the-loop safety
- Implemented offline evaluation suites and example API payloads for all three services

### Advanced
- Led end-to-end design of a production ML portfolio spanning tabular prediction (MLflow + drift monitoring), personalized hybrid retrieval (embeddings + ranking), and LLM-powered MLOps agents with full traceability
- Reduced model deployment risk via schema validation, performance gates, policy engines, and audit trails; maintained continuous improvement cadence with CHANGELOG and release tags

---

## Customization Tips

1. Replace `yourusername` in CI badge URLs with your GitHub username
2. Add real metrics after running evaluation scripts (e.g., "ROC-AUC 0.87 on validation set")
3. Add deployment URLs when you deploy to Railway, Fly.io, or AWS
4. Link to specific commits or PRs that demonstrate key milestones
5. Pick 2–3 bullets per role type — do not use all of them on one resume
