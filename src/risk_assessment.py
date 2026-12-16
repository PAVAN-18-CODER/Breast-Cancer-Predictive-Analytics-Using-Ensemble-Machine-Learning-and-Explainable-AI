"""Risk stratification based on model-estimated malignant probability."""
from __future__ import annotations

import config


def malignant_probability(model, X) -> float:
    """P(malignant) for a single preprocessed sample."""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pos = classes.index(0) if 0 in classes else 1
    return float(proba[0][pos])


def risk_category(prob: float,
                  thresholds: dict | None = None) -> str:
    """Map a malignant probability to Low/Medium/High risk.

    Thresholds are configurable demo cut-offs, NOT clinically validated.
    """
    t = thresholds or config.RISK_THRESHOLDS
    if prob < t["low_max"]:
        return "low"
    if prob < t["medium_max"]:
        return "medium"
    return "high"


def assess(model, X_row) -> dict:
    """Full risk assessment for one preprocessed sample."""
    prob = malignant_probability(model, X_row)
    pred = int(model.predict(X_row)[0])
    cat = risk_category(prob)
    return {
        "predicted_class": pred,
        "predicted_label": config.CLASS_NAMES.get(pred, str(pred)),
        "malignant_probability": prob,
        "risk_category": cat,
        "risk_label": config.RISK_LABELS[cat],
        "thresholds": config.RISK_THRESHOLDS,
    }
