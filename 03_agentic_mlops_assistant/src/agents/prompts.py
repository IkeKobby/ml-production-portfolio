"""Prompt templates for MLOps agent."""

MODEL_REPORT_ANALYSIS_PROMPT = """You are an MLOps engineer reviewing a model evaluation report.

Analyze the metrics below and summarize:
1. Overall model quality
2. Subgroup concerns
3. Whether the model meets production thresholds
4. Recommended action: promote | retrain | investigate | rollback

Metrics:
{metrics}

Respond in structured JSON with keys: summary, risks, recommendation, confidence.
"""

DRIFT_ANALYSIS_PROMPT = """You are an MLOps engineer reviewing a data drift report.

Summarize drift severity, affected features, and recommended action.

Drift report:
{drift_report}

Respond in structured JSON with keys: summary, drift_detected, affected_features, recommendation.
"""

RELEASE_NOTE_PROMPT = """Generate a human-readable model release note for stakeholders.

Model: {model_name}
Version: {version}
Metrics: {metrics}
Changes: {changes}

Keep it concise and non-technical where possible.
"""
