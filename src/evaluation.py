"""Evaluation helpers: metric summaries and matplotlib figures."""
from __future__ import annotations

import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.ensemble import MODEL_LABELS

MODEL_ORDER = ["rf", "xgb", "gb", "lr", "svc", "mlp", "ensemble"]


def load_all_metrics() -> dict:
    return json.loads(config.METRICS_PATH.read_text())


def metric_table() -> pd.DataFrame:
    """Test-set metrics for all models incl. ensemble, plus CV mean±std."""
    data = load_all_metrics()
    rows = []
    for key in MODEL_ORDER:
        m = data.get("models", {}).get(key)
        if not m:
            continue
        t, cv = m["test"], m.get("cv", {})
        rows.append({
            "model": m.get("name", MODEL_LABELS.get(key, key)),
            "key": key,
            "accuracy": t["accuracy"],
            "precision": t["precision_malignant"],
            "recall": t["recall_malignant"],
            "f1": t["f1_malignant"],
            "auc": t["auc"],
            "brier": t["brier_score"],
            "cv_acc_mean": cv.get("accuracy", {}).get("mean", np.nan),
            "cv_acc_std": cv.get("accuracy", {}).get("std", np.nan),
            "threshold": t["threshold"],
        })
    return pd.DataFrame(rows)


def confusion_matrix_figure(model_key: str) -> bytes:
    data = load_all_metrics()
    # Stored confusion_matrix is malignant-first (rows/cols: Malignant, Benign)
    # — see evaluate_probabilities(labels=[1, 0]).
    cm = np.array(data["models"][model_key]["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Malignant", "Benign"],
                yticklabels=["Malignant", "Benign"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {MODEL_LABELS.get(model_key, model_key)}")
    return _fig_to_png(fig)


def roc_curve_figure() -> bytes:
    """Overlay ROC curves for all models."""
    data = load_all_metrics()
    fig, ax = plt.subplots(figsize=(6, 5))
    for key in MODEL_ORDER:
        m = data.get("models", {}).get(key)
        if not m:
            continue
        roc = m["test"]["roc_curve"]
        ax.plot(roc["fpr"], roc["tpr"],
                label=f"{MODEL_LABELS.get(key, key)} (AUC={m['test']['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison (test set)")
    ax.legend(loc="lower right", fontsize=8)
    return _fig_to_png(fig)


def calibration_figure(model_key: str = "ensemble") -> bytes:
    """Reliability (calibration) diagram for one model."""
    data = load_all_metrics()
    cal = data["models"][model_key]["calibration"]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.plot(cal["mean_predicted"], cal["fraction_positive"], "o-",
            color=config.COLORS["primary"], label="Model")
    ax.set_xlabel("Mean predicted P(malignant)")
    ax.set_ylabel("Fraction actually malignant")
    ax.set_title(
        f"Calibration — {MODEL_LABELS.get(model_key, model_key)} "
        f"(Brier={cal['brier_score']:.3f})")
    ax.legend(fontsize=9)
    return _fig_to_png(fig)


def metrics_bar_figure() -> bytes:
    df = metric_table()
    if df.empty:
        return b""
    plot_df = df.set_index("model")[
        ["accuracy", "precision", "recall", "f1", "auc"]]
    ax = plot_df.plot(
        kind="bar", figsize=(10, 5),
        color=[config.COLORS["primary"], config.COLORS["secondary"],
               config.COLORS["accent"], "#7FB5B5", "#4A6FA5"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test-Set Performance Comparison")
    ax.legend(loc="lower right", fontsize=8)
    plt.xticks(rotation=25, ha="right")
    return _fig_to_png(ax.figure)


def _fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
