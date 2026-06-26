# Maintenance Plan

A practical cadence for keeping this portfolio active, credible, and interview-ready.

---

## Philosophy

Hiring teams notice **sustained ownership**, not one-time scaffolds. This plan turns the portfolio into a living system you maintain on a predictable schedule.

---

## Weekly (30–60 minutes)

| Task | Details |
|---|---|
| **Commit at least once** | Bug fix, doc update, test, config tweak, or monitoring report |
| **Run CI locally** | `make lint && make test` before pushing |
| **Review open issues** | Triage, close stale items, pick one for next week |
| **Learning log** | Copy [weekly_learning_log_template.md](./weekly_learning_log_template.md) and fill in what you learned |

**Suggested weekly rotation:**

| Week | Primary project | Example task |
|---|---|---|
| 1 | Project 01 | Add/improve evaluation metric or drift check |
| 2 | Project 02 | Improve retrieval or add offline eval query |
| 3 | Project 03 | Extend agent policy or add report parser |
| 4 | Cross-cutting | README polish, dependency update, CI improvement |

---

## Monthly (2–4 hours)

| Task | Details |
|---|---|
| **Model evaluation** | Re-run `scripts/run_evaluation.py` on each project; record metrics in MODEL_CARD.md |
| **Monitoring update** | Run `scripts/run_monitoring.py`; archive report under `reports/monitoring_reports/` |
| **Dependency audit** | Update patch versions in `pyproject.toml`; run full test suite |
| **README review** | Ensure setup instructions still work on a clean machine |
| **CHANGELOG entry** | Add a dated section to each project's CHANGELOG.md |

---

## Quarterly (half day)

| Task | Details |
|---|---|
| **Retraining experiment** | Project 01: retrain with new data or hyperparameters; compare champion vs challenger |
| **Embedding refresh** | Project 02: regenerate item embeddings if catalog changed |
| **Agent evaluation** | Project 03: compare agent recommendations against expert labels |
| **Architecture review** | Update ARCHITECTURE.md if design changed |
| **Release tag** | Tag a version on GitHub (see Release Tags below) |

---

## Issue Tracking

Use GitHub Issues with the provided templates:

| Template | When to use |
|---|---|
| [Bug report](../.github/ISSUE_TEMPLATE/bug_report.yml) | Broken API, failing test, bad config |
| [Model improvement](../.github/ISSUE_TEMPLATE/model_improvement.yml) | Better metrics, new algorithm, feature engineering |
| [Monitoring alert](../.github/ISSUE_TEMPLATE/monitoring_alert.yml) | Drift detected, performance degradation |
| [Documentation task](../.github/ISSUE_TEMPLATE/documentation_task.yml) | README, model card, architecture updates |
| [Feature request](../.github/ISSUE_TEMPLATE/feature_request.yml) | New endpoint, integration, tooling |

**Labels to create:** `bug`, `enhancement`, `model`, `monitoring`, `docs`, `good-first-issue`

---

## Release Tags

Tag meaningful milestones so the repo shows version history:

```bash
# After a meaningful batch of work on Project 01
git tag -a v0.2.0-predictive -m "Predictive service: MLflow registry + drift monitoring"
git push origin v0.2.0-predictive

# Portfolio-wide milestone
git tag -a v0.3.0 -m "Portfolio: all three APIs dockerized with CI"
git push origin v0.3.0
```

Suggested tagging cadence: **every 4–8 weeks** or after completing a PORTFOLIO_ROADMAP week.

---

## README Updates

Update README when you:

- Add or change an API endpoint
- Change setup steps or dependencies
- Achieve a new evaluation metric worth highlighting
- Deploy to a cloud URL

Keep the **Resume Bullet Draft** section at the bottom of each project README current with your latest numbers.

---

## Retraining Experiments (Project 01)

1. Run ingestion: `python scripts/run_ingestion.py`
2. Train candidate: `python scripts/run_training.py`
3. Evaluate: `python scripts/run_evaluation.py`
4. Compare against champion in MLflow or local reports
5. If improved, promote model and update MODEL_CARD.md + CHANGELOG.md
6. Optionally feed evaluation report to Project 03 agent for promote/retrain recommendation

---

## Model Monitoring Updates (All Projects)

| Project | Monitoring focus | Script |
|---|---|---|
| 01 Predictive | Data drift, prediction drift, performance | `scripts/run_monitoring.py` |
| 02 Recommender | Search latency, CTR proxy, embedding drift | `scripts/run_monitoring.py` |
| 03 MLOps Agent | Decision quality, policy override rate | `scripts/run_monitoring.py` |

Archive outputs to `reports/monitoring_reports/` (gitignored) but commit **example reports** under `examples/` when they illustrate API behavior.

---

## Health Check Commands

```bash
# Full portfolio health check
make setup    # once after clone
make lint
make test
make format-check   # verify formatting without modifying files

# Per-project API smoke test
cd 01_predictive_ml_service && uvicorn app.main:app --port 8001 &
curl http://localhost:8001/health
```

---

## Red Flags to Avoid

- No commits for 30+ days
- README setup steps that fail on a fresh clone
- CI broken on `main`
- Placeholder metrics never replaced with real numbers
- Secrets or large artifacts committed to Git
