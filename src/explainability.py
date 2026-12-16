"""Explainable AI: SHAP (global + local) and LIME (local) explanations."""
from __future__ import annotations

import io
import joblib

import numpy as np
import pandas as pd

import config

# Lazily-initialised explainers (expensive to build).
_SHAP_EXPLAINER = None
_LIME_EXPLAINER = None
_LIME_BACKGROUND = None


def load_ensemble():
    return joblib.load(config.ENSEMBLE_MODEL_PATH)


# ------------------------------- SHAP ---------------------------------------

def get_shap_explainer(model=None):
    """TreeExplainer over the soft-voting ensemble's RandomForest member is
    avoided; instead explain the full ensemble via its predict_proba using
    KernelExplainer would be slow — so we explain the ensemble through the
    RandomForest base learner for exact TreeSHAP, and document this choice."""
    global _SHAP_EXPLAINER
    if _SHAP_EXPLAINER is None:
        import shap
        model = model or joblib.load(config.RF_MODEL_PATH)
        _SHAP_EXPLAINER = shap.TreeExplainer(model)
    return _SHAP_EXPLAINER


def shap_values_for(model, X: np.ndarray) -> np.ndarray:
    """SHAP values for samples X (already preprocessed)."""
    explainer = get_shap_explainer(model)
    sv = explainer.shap_values(X)
    # For binary sklearn RF, returns list [class0, class1] or 3-D array.
    pos = 0 if _is_malignant_first(model) else 1
    if isinstance(sv, list):
        return np.asarray(sv[pos])
    arr = np.asarray(sv)
    if arr.ndim == 3:
        return arr[:, :, pos]
    return arr


def _is_malignant_first(model) -> bool:
    classes = list(model.classes_)
    return classes.index(0) == 0 if 0 in classes else False


def shap_global_summary_png(model=None, X_background=None,
                            max_samples: int = 100) -> bytes:
    """Beeswarm summary plot of global feature importance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    model = model or joblib.load(config.RF_MODEL_PATH)
    if X_background is None:
        data = joblib.load(config.TRAIN_TEST_SPLIT_PATH)
        X_background = data["train"][0].sample(
            n=min(max_samples, len(data["train"][0])),
            random_state=config.RANDOM_STATE,
        )
    explainer = get_shap_explainer(model)
    sv = explainer.shap_values(X_background)
    if isinstance(sv, list):
        sv = sv[0] if _is_malignant_first(model) else sv[1]
    elif np.asarray(sv).ndim == 3:
        sv = np.asarray(sv)[:, :, 0 if _is_malignant_first(model) else 1]

    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, X_background, show=False, max_display=15)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def shap_force_png(model, X_row: pd.DataFrame) -> bytes:
    """Force-plot style waterfall PNG for a single prediction (malignant)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    model = model or joblib.load(config.RF_MODEL_PATH)
    explainer = get_shap_explainer(model)
    sv = explainer.shap_values(X_row)
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        idx = 0 if _is_malignant_first(model) else 1
        expected = expected[idx]
    if isinstance(sv, list):
        sv = sv[0] if _is_malignant_first(model) else sv[1]
    elif np.asarray(sv).ndim == 3:
        sv = np.asarray(sv)[0, :, 0 if _is_malignant_first(model) else 1]

    fig = plt.figure(figsize=(10, 3.2))
    shap.force_plot(
        expected, np.asarray(sv).reshape(1, -1), X_row.iloc[[0]],
        matplotlib=True, show=False,
    )
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def shap_feature_contributions(model, X_row: pd.DataFrame,
                               top_n: int = 10) -> pd.DataFrame:
    """Return per-feature SHAP contributions for one sample, sorted."""
    sv = shap_values_for(model, X_row.values)
    contrib = pd.DataFrame({
        "feature": X_row.columns,
        "shap_value": np.asarray(sv).reshape(-1),
        "feature_value": X_row.iloc[0].values,
    })
    contrib["abs_shap"] = contrib["shap_value"].abs()
    return contrib.sort_values("abs_shap", ascending=False).head(top_n)


# -------------------------------- LIME --------------------------------------

def get_lime_explainer():
    """LimeTabularExplainer trained on scaled training data, explaining the
    soft-voting ensemble's P(malignant)."""
    global _LIME_EXPLAINER, _LIME_BACKGROUND
    if _LIME_EXPLAINER is None:
        from lime.lime_tabular import LimeTabularExplainer

        data = joblib.load(config.TRAIN_TEST_SPLIT_PATH)
        X_train, y_train = data["train"]
        X_train = pd.DataFrame(X_train)
        _LIME_BACKGROUND = X_train.sample(
            n=min(2000, len(X_train)), random_state=config.RANDOM_STATE
        )
        feature_names = list(X_train.columns)
        _LIME_EXPLAINER = LimeTabularExplainer(
            _LIME_BACKGROUND.values,
            feature_names=feature_names,
            class_names=["Malignant", "Benign"],
            mode="classification",
            discretize_continuous=True,
        )
    return _LIME_EXPLAINER


def ensemble_predict_fn(x: np.ndarray) -> np.ndarray:
    """Return full 2-class probability matrix from the soft-voting ensemble."""
    return load_ensemble().predict_proba(x)


def lime_explain_row(X_row: pd.DataFrame, num_features: int = 10,
                     num_samples: int = 5000):
    """Explain one preprocessed sample; returns the LIME explanation object."""
    explainer = get_lime_explainer()
    exp = explainer.explain_instance(
        X_row.values[0], ensemble_predict_fn,
        num_features=num_features, num_samples=num_samples,
        labels=(0,),  # explain the malignant class specifically
    )
    return exp


def lime_html(exp) -> str:
    return exp.as_html()


def lime_feature_table(exp, class_id: int = 0) -> pd.DataFrame:
    """Feature contributions for the malignant class.

    LIME keys local_exp by class name when class_names were supplied, so we
    try the integer id first, then fall back to the 'Malignant' label.
    """
    local_exp = exp.local_exp
    key = class_id if class_id in local_exp else "Malignant"
    if key not in local_exp:
        key = list(local_exp.keys())[class_id]
    local = local_exp[key]
    # local_exp values are lists of (feature_index, weight) tuples; map indices
    # to human-readable feature names.
    names = get_lime_explainer().feature_names
    entries = getattr(local, "exp_list", local)
    rows = []
    for feature, weight in entries:
        name = names[int(feature)] if str(feature).lstrip("-").isdigit() \
            else str(feature)
        rows.append({"feature": name, "weight": float(weight)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["direction"] = np.where(df["weight"] >= 0, "increases risk",
                               "decreases risk")
    return df
