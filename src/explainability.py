"""Explainable AI: SHAP (global + local) and LIME (local) explanations.

Models are sklearn Pipelines operating on RAW features:
    StandardScaler -> SelectKBest -> classifier

SHAP note: TreeSHAP is computed on the Random Forest classifier *inside* its
pipeline, using the preprocessed (scaled + selected) feature matrix. Every
chart is labelled accordingly — SHAP explains the RF base learner, while LIME
explains the full soft-voting ensemble on raw features.
"""
from __future__ import annotations

import io
import json
import joblib

import numpy as np
import pandas as pd

import config
from src.data_preprocessing import (
    selected_feature_names, transform_preprocessor,
)
from src.ensemble import MODEL_LABELS, ensemble_info, load_model
from src.train_models import malignant_proba_index

_SHAP_EXPLAINER = None
_LIME_EXPLAINER = None

SHAP_SCOPE_LABEL = ("SHAP values — Random Forest base learner "
                    "(exact TreeSHAP on scaled+selected features)")


# ------------------------------- helpers ------------------------------------

def load_preprocessor():
    return joblib.load(config.PREPROCESSOR_PATH)


def load_split():
    return joblib.load(config.SPLIT_PATH)


def preprocess_raw(X_raw: pd.DataFrame) -> pd.DataFrame:
    """Raw features -> scaled+selected DataFrame (same transform the models use)."""
    return transform_preprocessor(load_preprocessor(), X_raw)


def feature_value_table(X_raw_row: pd.DataFrame) -> pd.DataFrame:
    """Original measurement values beside the scaled values the model sees."""
    pre = load_preprocessor()
    scaled = preprocess_raw(X_raw_row)
    rows = []
    scaled_lookup = {c: float(scaled.iloc[0][c]) for c in scaled.columns}
    for feat in X_raw_row.columns:
        rows.append({
            "feature": feat,
            "raw_value": float(X_raw_row.iloc[0][feat]),
            "scaled_value": scaled_lookup.get(feat, np.nan),
        })
    return pd.DataFrame(rows)


# ------------------------------- SHAP ---------------------------------------

def _rf_clf():
    """The fitted RandomForest classifier inside its pipeline."""
    pipe = load_model("rf")
    return pipe.named_steps["clf"]


def _is_malignant_first(clf) -> bool:
    classes = list(clf.classes_)
    return (classes.index(0) == 0) if 0 in classes else False


def get_shap_explainer(clf=None):
    """TreeExplainer on the RF classifier (exact, fast for tree ensembles)."""
    global _SHAP_EXPLAINER
    if _SHAP_EXPLAINER is None:
        import shap
        clf = clf or _rf_clf()
        _SHAP_EXPLAINER = shap.TreeExplainer(clf)
    return _SHAP_EXPLAINER


def _sv_for(clf, X_sel: pd.DataFrame) -> np.ndarray:
    """SHAP values for the malignant class of a binary RF."""
    sv = get_shap_explainer(clf).shap_values(X_sel)
    pos = 0 if _is_malignant_first(clf) else 1
    if isinstance(sv, list):
        return np.asarray(sv[pos])
    arr = np.asarray(sv)
    if arr.ndim == 3:
        return arr[:, :, pos]
    return arr


def shap_global_summary_png(max_samples: int = 100) -> bytes:
    """Beeswarm summary plot of global feature importance (RF member)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    clf = _rf_clf()
    X_train_raw, _ = load_split()["train"]
    X_bg = X_train_raw.sample(
        n=min(max_samples, len(X_train_raw)),
        random_state=config.RANDOM_STATE)
    X_sel = preprocess_raw(X_bg)
    sv = _sv_for(clf, X_sel)

    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, X_sel, show=False, max_display=15)
    fig.suptitle(SHAP_SCOPE_LABEL, fontsize=9, y=1.02)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def shap_force_png(X_raw_row: pd.DataFrame) -> bytes:
    """Force-plot style waterfall PNG for one RAW-feature sample (malignant)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    clf = _rf_clf()
    X_sel = preprocess_raw(X_raw_row)
    explainer = get_shap_explainer(clf)
    sv = _sv_for(clf, X_sel)
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        expected = expected[0 if _is_malignant_first(clf) else 1]

    fig = plt.figure(figsize=(10, 3.4))
    shap.force_plot(
        expected, np.asarray(sv).reshape(1, -1), X_sel.iloc[[0]],
        matplotlib=True, show=False,
        feature_names=list(X_sel.columns),
    )
    fig.suptitle(SHAP_SCOPE_LABEL, fontsize=8, y=1.05)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def shap_feature_contributions(X_raw_row: pd.DataFrame,
                               top_n: int = 10) -> pd.DataFrame:
    """Per-feature SHAP contributions for one RAW sample, sorted by |SHAP|.

    Returns raw + scaled values alongside contributions.
    """
    clf = _rf_clf()
    X_sel = preprocess_raw(X_raw_row)
    sv = _sv_for(clf, X_sel)
    contrib = pd.DataFrame({
        "feature": X_sel.columns,
        "shap_value": np.asarray(sv).reshape(-1),
        "scaled_value": X_sel.iloc[0].values,
    })
    raw_vals = X_raw_row.iloc[0]
    contrib["raw_value"] = [
        float(raw_vals[f]) if f in raw_vals.index else np.nan
        for f in contrib["feature"]
    ]
    contrib["abs_shap"] = contrib["shap_value"].abs()
    return contrib.sort_values("abs_shap", ascending=False).head(top_n)


# ------------------------------- LIME ---------------------------------------

def get_lime_explainer():
    """LimeTabularExplainer on RAW training features explaining the ensemble."""
    global _LIME_EXPLAINER
    if _LIME_EXPLAINER is None:
        from lime.lime_tabular import LimeTabularExplainer
        X_train_raw, _ = load_split()["train"]
        bg = X_train_raw.sample(
            n=min(2000, len(X_train_raw)),
            random_state=config.RANDOM_STATE)
        _LIME_EXPLAINER = LimeTabularExplainer(
            bg.values,
            feature_names=list(bg.columns),
            class_names=["Malignant", "Benign"],
            mode="classification",
            discretize_continuous=True,
        )
    return _LIME_EXPLAINER


def ensemble_predict_fn(x: np.ndarray) -> np.ndarray:
    """Full 2-class probability matrix from the soft-voting ensemble."""
    return load_model("ensemble").predict_proba(np.asarray(x))


def lime_explain_row(X_raw_row: pd.DataFrame, num_features: int = 10,
                     num_samples: int = 5000):
    """Explain one RAW-feature sample; returns the LIME explanation object."""
    explainer = get_lime_explainer()
    return explainer.explain_instance(
        X_raw_row.values[0], ensemble_predict_fn,
        num_features=num_features, num_samples=num_samples,
        labels=(0,),  # explain the malignant class specifically
    )


def lime_html(exp) -> str:
    return exp.as_html()


def lime_feature_table(exp, class_id: int = 0) -> pd.DataFrame:
    """Feature contributions for the malignant class, with names + weights."""
    local_exp = exp.local_exp
    key = class_id if class_id in local_exp else "Malignant"
    if key not in local_exp:
        key = list(local_exp.keys())[class_id]
    local = local_exp[key]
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
