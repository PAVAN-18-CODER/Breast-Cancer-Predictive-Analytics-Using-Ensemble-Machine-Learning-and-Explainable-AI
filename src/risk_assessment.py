"""Risk stratification based on model-estimated malignant probability."""
from __future__ import annotations

import numpy as np

import config


def malignant_probability(prob_or_model, X=None) -> float:
    """Return P(malignant). Accepts either a probability array (len>=1)
    or (model, X) pair."""
    if X is None:
        prob = prob_or_model
    else:
        from src.train_models import malignant_proba
        prob = malignant_proba(prob_or_model, X)
    return float(np.asarray(prob).ravel()[0])


def risk_category(prob: float, predicted_class: int | None = None,
                  thresholds: dict | None = None) -> str:
    """Map P(malignant) to low/medium/high.

    Consistency rule (documented demo behaviour):
      * predicted malignant  -> never "low"
      * predicted benign     -> never "high"
    Thresholds themselves are configurable demo cut-offs in config.py and are
    NOT clinically validated.
    """
    t = thresholds or config.RISK_THRESHOLDS
    if prob < t["low_max"]:
        cat = "low"
    elif prob < t["medium_max"]:
        cat = "medium"
    else:
        cat = "high"

    if predicted_class == 0 and cat == "low":      # malignant prediction
        cat = "medium"
    elif predicted_class == 1 and cat == "high":   # benign prediction
        cat = "medium"
    return cat


def assess(prob: float, predicted_class: int) -> dict:
    """Full risk assessment from a malignant probability and predicted class."""
    cat = risk_category(prob, predicted_class)
    return {
        "predicted_class": int(predicted_class),
        "predicted_label": config.CLASS_NAMES.get(int(predicted_class),
                                                  str(predicted_class)),
        "malignant_probability": float(prob),
        "risk_category": cat,
        "risk_label": config.RISK_LABELS[cat],
        "thresholds": config.RISK_THRESHOLDS,
        "decision_threshold": None,  # filled by caller if known
    }
