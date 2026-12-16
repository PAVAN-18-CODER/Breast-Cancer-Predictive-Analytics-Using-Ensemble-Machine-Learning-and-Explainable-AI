"""Ensemble helpers: loading, weighted probabilities, model comparison."""
from __future__ import annotations

import json
import joblib
import numpy as np

import config
from src.train_models import malignant_proba, malignant_proba_index

MODEL_PATH_ATTR = {
    "rf": "RF_MODEL_PATH",
    "xgb": "XGB_MODEL_PATH",
    "gb": "GB_MODEL_PATH",
    "lr": "LR_MODEL_PATH",
    "svc": "SVC_MODEL_PATH",
    "mlp": "MLP_MODEL_PATH",
}

MODEL_LABELS = {k: config.MODEL_PARAMS[k]["name"] for k in MODEL_PATH_ATTR}
MODEL_LABELS["ensemble"] = "Soft-Voting Ensemble"


def load_model(key: str):
    """Load a trained pipeline/ensemble. Raises FileNotFoundError with a
    helpful message if the artefact is missing."""
    path = config.ENSEMBLE_MODEL_PATH if key == "ensemble" \
        else getattr(config, MODEL_PATH_ATTR[key])
    if not path.exists():
        raise FileNotFoundError(
            f"Model artefact not found: {path}. "
            "Run `python train.py` (or `python -m src.data_preprocessing && "
            "python -m src.train_models`) first."
        )
    return joblib.load(path)


def ensemble_info() -> dict:
    if config.ENSEMBLE_INFO_PATH.exists():
        return json.loads(config.ENSEMBLE_INFO_PATH.read_text())
    return {"members": config.ENSEMBLE_MEMBERS,
            "weights": {m: 1 / len(config.ENSEMBLE_MEMBERS)
                        for m in config.ENSEMBLE_MEMBERS},
            "weight_source": "uniform (fallback)",
            "threshold": 0.5}


def ensemble_threshold() -> float:
    return float(ensemble_info().get("threshold", 0.5))


def model_threshold(key: str) -> float:
    """Decision threshold tuned on OOF training predictions."""
    path = config.THRESHOLDS_PATH
    if path.exists():
        data = json.loads(path.read_text())
        if key in data:
            return float(data[key]["oof_threshold"])
    return 0.5


def predict_malignant_probability(model_key: str, X) -> np.ndarray:
    """P(malignant) for raw-feature input X (DataFrame or ndarray)."""
    model = load_model(model_key)
    return malignant_proba(model, X)


def predict_class(model_key: str, X) -> np.ndarray:
    """Predicted labels using each model's tuned decision threshold."""
    prob = predict_malignant_probability(model_key, X)
    thr = ensemble_threshold() if model_key == "ensemble" \
        else model_threshold(model_key)
    # malignant (prob >= thr) -> label 0 ; benign -> label 1
    return np.where(prob >= thr, 0, 1)


def compare_models() -> dict:
    """Aggregate test metrics for every model + ensemble for the UI."""
    data = json.loads(config.METRICS_PATH.read_text())
    out = {}
    for key, m in data.get("models", {}).items():
        t = m["test"]
        cv = m.get("cv", {})
        out[key] = {
            "label": m.get("name", key),
            "accuracy": t["accuracy"],
            "precision": t["precision_malignant"],
            "recall": t["recall_malignant"],
            "f1": t["f1_malignant"],
            "auc": t["auc"],
            "brier": t["brier_score"],
            "cv_accuracy_mean": cv.get("accuracy", {}).get("mean"),
            "cv_accuracy_std": cv.get("accuracy", {}).get("std"),
        }
    return out
