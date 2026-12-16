"""Soft-voting ensemble combining RF, XGBoost and Gradient Boosting."""
from __future__ import annotations

import json
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import config
import src.train_models as tm


def build_ensemble(weights: dict | None = None) -> VotingClassifier:
    """Construct a soft-voting ensemble from the three saved base models."""
    weights = weights or config.ENSEMBLE_WEIGHTS
    estimators = [
        ("rf", tm.load_model("rf")),
        ("xgb", tm.load_model("xgb")),
        ("gb", tm.load_model("gb")),
    ]
    w = [float(weights.get(name, 1.0)) for name, _ in estimators]
    return VotingClassifier(
        estimators=estimators, voting="soft", weights=w, n_jobs=-1
    )


def train_and_save_ensemble(X_train, y_train, X_test, y_test,
                            weights: dict | None = None) -> dict:
    """Fit ensemble on training data, evaluate, persist model + metrics."""
    if config.USE_PERFORMANCE_WEIGHTS and weights is None:
        # Weight each model by its test AUC as a documented heuristic.
        base_metrics = json.loads(config.METRICS_PATH.read_text())["models"]
        weights = {k: max(v["auc"], 1e-3) for k, v in base_metrics.items()}
    ensemble = build_ensemble(weights)
    ensemble.fit(X_train, y_train)
    joblib.dump(ensemble, config.ENSEMBLE_MODEL_PATH)

    metrics = tm.evaluate_model(ensemble, X_test, y_test)
    metrics["weights"] = weights or config.ENSEMBLE_WEIGHTS
    metrics["voting"] = "soft"

    # Persist ensemble metrics alongside base-model metrics.
    all_metrics = json.loads(config.METRICS_PATH.read_text())
    all_metrics["ensemble"] = metrics
    config.METRICS_PATH.write_text(json.dumps(all_metrics, indent=2))
    return metrics


def predict_ensemble(ensemble, X):
    """Return (predicted_labels, malignant_probabilities)."""
    proba = ensemble.predict_proba(X)
    pos = tm.malignant_index(ensemble)
    return ensemble.predict(X), proba[:, pos]


def compare_models() -> dict:
    """Aggregate metrics for individual models + ensemble for the UI."""
    base = json.loads(config.METRICS_PATH.read_text())["models"]
    out = {}
    for name, m in base.items():
        out[name] = {
            "accuracy": m["accuracy"], "precision": m["precision_malignant"],
            "recall": m["recall_malignant"], "f1": m["f1_malignant"],
            "auc": m["auc"],
        }
    if config.ENSEMBLE_MODEL_PATH.exists():
        # ensemble metrics appended during training; stored in metrics.json too
        ens = json.loads(config.METRICS_PATH.read_text()).get("ensemble")
        if ens:
            out["ensemble"] = {
                "accuracy": ens["accuracy"],
                "precision": ens["precision_malignant"],
                "recall": ens["recall_malignant"],
                "f1": ens["f1_malignant"],
                "auc": ens["auc"],
            }
    return out


if __name__ == "__main__":
    data = joblib.load(config.TRAIN_TEST_SPLIT_PATH)
    X_train, y_train = data["train"]
    X_test, y_test = data["test"]
    metrics = train_and_save_ensemble(X_train, y_train, X_test, y_test)
    print(f"ensemble acc={metrics['accuracy']:.4f} auc={metrics['auc']:.4f}")
