# Model Card — Churn Predictor

## Model Details

| Field | Value |
|---|---|
| **Model name** | churn_predictor |
| **Version** | 0.1.0 (scaffold) |
| **Type** | Binary classification |
| **Algorithm** | Logistic Regression (default baseline) |
| **Framework** | scikit-learn Pipeline |
| **Owner** | ML Production Portfolio |

## Intended Use

- **Primary use:** Predict customer churn probability for retention campaigns
- **Users:** Data science team, CRM operations, product analytics
- **Out of scope:** Credit decisions, legal eligibility determinations

## Training Data

See [DATA_CARD.md](./DATA_CARD.md). Default domain uses tabular customer subscription features.

## Evaluation Results

| Metric | Validation (placeholder) |
|---|---|
| ROC-AUC | TODO |
| F1 | TODO |
| Precision | TODO |
| Recall | TODO |

> Run `python scripts/run_evaluation.py` after training to populate metrics.

## Ethical Considerations

- Monitor subgroup performance across contract types and demographics
- Avoid using protected attributes as direct features without fairness review
- Human review required before automated retention actions

## Caveats & Recommendations

- Model uses placeholder/mock inference when no artifact is loaded
- Retrain when data drift exceeds configured threshold
- Validate feature schema on every API request in production

## Monitoring

- Data drift: weekly comparison vs reference dataset
- Performance: track rolling ROC-AUC when labels available
- Alerts: log-based (extend to Slack/email)

## Changelog

| Version | Date | Changes |
|---|---|---|
| 0.1.0 | 2026-06 | Initial scaffold with baseline pipeline |
