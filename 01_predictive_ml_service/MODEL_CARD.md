# Model Card — Churn Predictor

## Model Details

| Field | Value |
|---|---|
| **Model name** | churn_predictor |
| **Version** | 0.2-predictive-baseline |
| **Type** | Binary classification |
| **Champion algorithm** | Logistic Regression (sklearn Pipeline) |
| **Candidates evaluated** | Logistic Regression, Random Forest |
| **Selection metric** | Validation ROC-AUC |
| **Framework** | scikit-learn + ColumnTransformer |
| **Owner** | ML Production Portfolio |

## Model Candidates

| Model | Validation ROC-AUC | Validation F1 | Selected |
|---|---|---|---|
| Logistic Regression | **0.744** | 0.133 | Yes (champion) |
| Random Forest | 0.700 | 0.161 | No |

## Evaluation Results (validation holdout, n=400)

| Metric | Value |
|---|---|
| ROC-AUC | 0.744 |
| F1 | 0.133 |
| Precision | 1.000 |
| Recall | 0.071 |
| Accuracy | 0.870 |
| Threshold | 0.5 |

Full-dataset evaluation (n=2000): ROC-AUC 0.725, F1 0.126, Accuracy 0.868.

> Regenerate with `python scripts/run_training.py` and `python scripts/run_evaluation.py`.

## Intended Use

- **Primary use:** Predict customer churn probability for retention campaigns
- **Users:** Data science team, CRM operations, product analytics
- **Out of scope:** Credit decisions, legal eligibility determinations

## Training Data

See [DATA_CARD.md](./DATA_CARD.md). v0.2 uses a 2000-row synthetic churn dataset with ~14% positive rate.

## Limitations

- **v0.2 is a baseline production-style implementation**, not a final optimized model
- Synthetic data — not representative of production distributions
- **Low recall at default threshold** (validation recall ~7%) despite acceptable ROC-AUC (~0.74) — class imbalance; tune threshold or apply SMOTE/class weights in v0.3
- No calibration analysis or SHAP explanations yet
- Explanation field is a placeholder

## Next Milestone (v0.3 candidates)

- Threshold tuning for business-aligned precision/recall tradeoff
- Class imbalance handling (SMOTE, `class_weight`, stratified metrics)
- Stronger production evaluation (PR-AUC, cost-sensitive metrics)

## Ethical Considerations

- Monitor subgroup performance across contract types and demographics
- Avoid using protected attributes as direct features without fairness review
- Human review required before automated retention actions

## Monitoring Plan

| Signal | Method | Frequency |
|---|---|---|
| Data drift | Numeric mean shift + missingness (`scripts/run_monitoring.py`) | Weekly |
| Performance | Rolling ROC-AUC when labels available | Monthly |
| Alerts | Log-based (extend to Slack/email) | On threshold breach |

TODO: Evidently dashboards, MLflow registry integration.

## Changelog

| Version | Date | Changes |
|---|---|---|
| 0.2-predictive-baseline | 2026-06 | Real training pipeline, LR vs RF comparison, metadata JSON, monitoring reports |
| 0.1.0 | 2026-06 | Initial scaffold with mock inference |
