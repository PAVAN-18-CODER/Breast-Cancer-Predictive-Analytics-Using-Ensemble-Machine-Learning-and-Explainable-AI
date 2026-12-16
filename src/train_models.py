"""Model training, evaluation metrics and serialization."""
from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

import config

MODELS = {
    "rf": RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_split=5,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    ),
    "xgb": XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        subsample=0.9, colsample_bytree=0.9,
        random_state=config.RANDOM_STATE, eval_metric="logloss",
    ),
    "gb": GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3,
        random_state=config.RANDOM_STATE,
    ),
}

MODEL_PATHS = {
    "rf": config.RF_MODEL_PATH,
    "xgb": config.XGB_MODEL_PATH,
    "gb": config.GB_MODEL_PATH,
}


def malignant_index(model) -> int:
    """Index of the malignant class (label 0) in model.classes_."""
    classes = list(model.classes_)
    return classes.index(0) if 0 in classes else 1


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute full metric suite for a fitted classifier."""
    y_pred = model.predict(X_test)
    pos = malignant_index(model)
    y_prob = model.predict_proba(X_test)[:, pos]
    y_true_bin = (np.asarray(y_test) == 0).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=0, zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_true_bin, y_prob)
    auc = roc_auc_score(y_true_bin, y_prob)

    return {
        "accuracy": float(acc),
        "precision_malignant": float(prec),
        "recall_malignant": float(rec),
        "f1_malignant": float(f1),
        "auc": float(auc),
        "confusion_matrix": cm,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
    }


def train_all_models(X_train, y_train, X_test, y_test,
                     save: bool = True) -> dict:
    """Train RF / XGB / GB, evaluate, persist models and metrics."""
    results = {}
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        results[name] = evaluate_model(model, X_test, y_test)
        if save:
            joblib.dump(model, MODEL_PATHS[name])

    metrics = {
        "models": results,
        "positive_class": "malignant (label 0)",
        "dataset": config.DATASET_NAME,
        "test_size": int(len(X_test)),
    }
    if save:
        config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return results


def load_model(name: str):
    return joblib.load(MODEL_PATHS[name])


if __name__ == "__main__":
    bundle = joblib.load(config.PREPROCESSOR_PATH)
    data = joblib.load(config.TRAIN_TEST_SPLIT_PATH)
    X_train, y_train = data["train"]
    X_test, y_test = data["test"]
    res = train_all_models(X_train, y_train, X_test, y_test)
    for name, m in res.items():
        print(f"{name}: acc={m['accuracy']:.4f} auc={m['auc']:.4f} "
              f"f1={m['f1_malignant']:.4f}")
