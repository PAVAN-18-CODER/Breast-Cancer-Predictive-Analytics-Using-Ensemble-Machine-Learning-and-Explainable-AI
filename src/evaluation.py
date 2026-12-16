"""Evaluation helpers: metric summaries and matplotlib figures."""
from __future__ import annotations

import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config

MODEL_DISPLAY = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "gb": "Gradient Boosting",
    "ensemble": "Ensemble (Soft Voting)",
}


def load_all_metrics() -> dict:
    return json.loads(config.METRICS_PATH.read_text())


def metric_table() -> list[dict]:
    """Rows of {model, accuracy, precision, recall, f1, auc} for all models."""
    data = load_all_metrics()
    rows = []
    key_map = {"precision_malignant": "precision",
               "recall_malignant": "recall", "f1_malignant": "f1"}
    for name, m in data.get("models", {}).items():
        rows.append({"model": MODEL_DISPLAY.get(name, name),
                     "accuracy": m["accuracy"],
                     "precision": m["precision_malignant"],
                     "recall": m["recall_malignant"],
                     "f1": m["f1_malignant"], "auc": m["auc"]})
    ens = data.get("ensemble")
    if ens:
        rows.append({"model": MODEL_DISPLAY["ensemble"],
                     "accuracy": ens["accuracy"],
                     "precision": ens["precision_malignant"],
                     "recall": ens["recall_malignant"],
                     "f1": ens["f1_malignant"], "auc": ens["auc"]})
    return rows


def confusion_matrix_figure(model_key: str) -> bytes:
    """Render confusion matrix PNG bytes for a model key ('rf','xgb','gb','ensemble')."""
    data = load_all_metrics()
    cm = None
    if model_key == "ensemble":
        cm = np.array(data["ensemble"]["confusion_matrix"])
    else:
        cm = np.array(data["models"][model_key]["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Malignant", "Benign"],
                yticklabels=["Malignant", "Benign"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {MODEL_DISPLAY.get(model_key, model_key)}")
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def roc_curve_figure() -> bytes:
    """Overlay ROC curves for all models."""
    data = load_all_metrics()
    fig, ax = plt.subplots(figsize=(6, 5))
    curves = [(k, m) for k, m in data.get("models", {}).items()]
    if data.get("ensemble"):
        curves.append(("ensemble", data["ensemble"]))
    for key, m in curves:
        roc = m["roc_curve"]
        ax.plot(roc["fpr"], roc["tpr"],
                label=f"{MODEL_DISPLAY.get(key, key)} (AUC={m['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right", fontsize=8)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def metrics_bar_figure() -> bytes:
    """Grouped bar chart of accuracy/precision/recall/f1/AUC per model."""
    rows = metric_table()
    if not rows:
        return b""
    df = __import__("pandas").DataFrame(rows)
    df = df.set_index("model")[["accuracy", "precision", "recall", "f1", "auc"]]
    ax = df.plot(kind="bar", figsize=(9, 5),
                 color=[config.COLORS["primary"], config.COLORS["secondary"],
                        config.COLORS["accent"], "#7FB5B5", "#4A6FA5"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend(loc="lower right", fontsize=8)
    plt.xticks(rotation=20, ha="right")
    buf = io.BytesIO()
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
