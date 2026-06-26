# Production Machine Learning Systems Portfolio

**Predictive Modeling · Personalized Search/Recommendation · Agentic AI for MLOps**

[![CI](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/ml-production-portfolio/actions/workflows/ci.yml)

I built and maintained three production-style ML systems: a **predictive ML service**, a **personalized search and recommendation engine**, and an **agentic MLOps assistant**. Together, they demonstrate my ability to build, evaluate, monitor, deploy, and continuously improve ML systems in production-like environments.

---

## Projects

| # | Project | Capability | Port |
|---|---|---|---|
| 1 | [Predictive ML Service](./01_predictive_ml_service/) | Tabular ML, serving, drift monitoring, retraining | 8001 |
| 2 | [Personalized Search & Recommender](./02_personalized_search_recommender/) | Hybrid retrieval, ranking, personalization | 8002 |
| 3 | [Agentic MLOps Assistant](./03_agentic_mlops_assistant/) | Artifact inspection, policy engine, audit trail | 8003 |

Each project includes: professional README, model/data cards, architecture doc, Dockerfile, tests, CI, example API payloads, and CHANGELOG.

---

## Quick Start

```bash
git clone https://github.com/yourusername/ml-production-portfolio.git
cd ml-production-portfolio

# Install all projects
make setup

# Run lint, format check, and tests
make lint
make format-check
make test

# Start a project API (example: predictive service)
cd 01_predictive_ml_service
cp .env.example .env
uvicorn app.main:app --reload --port 8001
# Docs: http://localhost:8001/docs
```

### Docker

```bash
make docker-build
docker compose --profile predictive up -d    # port 8001
docker compose --profile recommender up -d   # port 8002
docker compose --profile mlops-agent up -d   # port 8003
```

---

## Repository Structure

```
ml-production-portfolio/
├── README.md                         # This file
├── RESUME_BULLETS.md                 # Role-specific resume bullets
├── PORTFOLIO_ROADMAP.md              # 12-week improvement plan
├── Makefile                          # Cross-project commands
├── docker-compose.yml
├── docs/
│   ├── portfolio_strategy.md         # Narrative and differentiation
│   ├── maintenance_plan.md           # Weekly/monthly maintenance cadence
│   └── weekly_learning_log_template.md
├── .github/
│   ├── workflows/ci.yml              # Lint, format, tests, import checks
│   └── ISSUE_TEMPLATE/               # Bug, model, monitoring, docs, feature
├── 01_predictive_ml_service/
├── 02_personalized_search_recommender/
└── 03_agentic_mlops_assistant/
```

Each project follows the same layout: `app/` (API), `src/` (ML pipelines), `tests/`, `configs/`, `scripts/`, `examples/`, and documentation (`MODEL_CARD.md`, `DATA_CARD.md`, `ARCHITECTURE.md`, `CHANGELOG.md`).

---

## Cross-Project Story

```mermaid
flowchart LR
    P1[Project 01<br/>Predictive ML] -->|evaluation reports| P3[Project 03<br/>MLOps Agent]
    P1 -->|drift reports| P3
    P3 -->|promote / retrain| P1
    P2[Project 02<br/>Recommender] -->|offline metrics| P3
```

- **Project 01** trains and serves models; generates evaluation and drift reports
- **Project 02** delivers personalized discovery with hybrid search
- **Project 03** inspects artifacts from Projects 01/02 and recommends safe lifecycle actions

---

## Documentation

| Document | Purpose |
|---|---|
| [docs/portfolio_strategy.md](./docs/portfolio_strategy.md) | Portfolio narrative and differentiation |
| [docs/maintenance_plan.md](./docs/maintenance_plan.md) | Weekly/monthly/quarterly maintenance cadence |
| [docs/weekly_learning_log_template.md](./docs/weekly_learning_log_template.md) | Track weekly progress |
| [PORTFOLIO_ROADMAP.md](./PORTFOLIO_ROADMAP.md) | 12-week milestone plan |
| [RESUME_BULLETS.md](./RESUME_BULLETS.md) | Resume bullets by role |

---

## CI / Quality

GitHub Actions runs on every push and PR:

- **Lint** — `ruff check`
- **Format check** — `ruff format --check`
- **Import sanity** — `tests/test_imports.py`
- **Tests** — `pytest`

Run locally: `make lint && make format-check && make test`

---

## Design Principles

1. **Production code in `src/` and `app/`** — notebooks for exploration only
2. **Configuration over hardcoding** — YAML configs, `.env` for secrets
3. **Testable modules** — unit tests for data, features, training, and API layers
4. **Incremental complexity** — scaffolds runnable today; ML logic grows over time
5. **Visible maintenance** — CHANGELOG, issue templates, weekly commit cadence
6. **No secrets or large artifacts in Git** — models, raw data, and reports are gitignored

---

## License

MIT — see [LICENSE](./LICENSE).
