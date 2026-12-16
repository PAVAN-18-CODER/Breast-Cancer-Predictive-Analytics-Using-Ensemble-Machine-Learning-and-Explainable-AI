"""Streamlit frontend for the Breast Cancer XAI-CDSS project.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
from src import evaluation as ev
from src import explainability as xa
from src import report_generation as rg
from src import risk_assessment as ra

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------ shared resources ----------------------------

@st.cache_resource
def load_bundle():
    return joblib.load(config.PREPROCESSOR_PATH)

@st.cache_resource
def load_split():
    return joblib.load(config.TRAIN_TEST_SPLIT_PATH)

@st.cache_resource
def load_ensemble():
    return joblib.load(config.ENSEMBLE_MODEL_PATH)

@st.cache_resource
def load_feature_meta():
    return json.loads(config.FEATURE_NAMES_PATH.read_text())


def raw_to_preprocessed(bundle, raw_df: pd.DataFrame) -> pd.DataFrame:
    from src.data_preprocessing import transform_preprocessor
    return transform_preprocessor(bundle, raw_df)


def sample_picker(key: str = "sample_idx") -> int:
    """Let the user pick a test-set sample for explanation pages."""
    X_test, y_test = load_split()["test"]
    labels = ["Malignant" if v == 0 else "Benign" for v in y_test]
    idx = st.selectbox(
        "Select a test sample",
        range(len(X_test)),
        format_func=lambda i: f"#{i} — actual: {labels[i]}",
        key=key,
    )
    return idx


# ============================== PAGE: HOME ==================================

def page_home():
    st.title("🩺 Breast Cancer Risk Assessment — XAI Dashboard")
    st.caption(config.APP_TAGLINE)
    st.info(config.DISCLAIMER, icon="⚠️")

    cols = st.columns(4)
    metrics = ev.load_all_metrics()
    ens = metrics.get("ensemble", {})
    cards = [
        ("Ensemble Accuracy", f"{ens.get('accuracy', 0):.3f}"),
        ("Ensemble AUC", f"{ens.get('auc', 0):.3f}"),
        ("Ensemble F1 (Malignant)", f"{ens.get('f1_malignant', 0):.3f}"),
        ("Dataset", "569 samples"),
    ]
    for c, (label, val) in zip(cols, cards):
        c.metric(label, val)

    st.subheader("Quick navigation")
    st.markdown(
        "- **Risk Assessment** — enter cell-nucleus measurements and get an "
        "ensemble prediction with risk category.\n"
        "- **SHAP / LIME Explainability** — understand which features drive "
        "each prediction.\n"
        "- **Model Comparison & Performance** — compare RF, XGBoost, "
        "Gradient Boosting and the soft-voting ensemble.\n"
        "- **Patient Risk Report** — download a PDF report."
    )

    st.subheader("System pipeline")
    st.code(
        "Raw measurements → StandardScaler → SelectKBest(20) → "
        "RF / XGBoost / GB → Soft-Voting Ensemble → Risk Category → "
        "SHAP + LIME explanation → PDF report",
        language="text",
    )


# ========================= PAGE: PROJECT OVERVIEW ===========================

def page_overview():
    st.title("Project Overview")
    meta = load_feature_meta()

    st.header("Problem Statement")
    st.write(
        "Breast cancer is among the most prevalent cancers worldwide. Early "
        "risk stratification can support clinical workflows, but black-box ML "
        "models are hard to trust in healthcare. This project builds an "
        "explainable AI clinical decision-support prototype that combines an "
        "ensemble of tree-based classifiers with SHAP and LIME explanations."
    )

    st.header("Dataset")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Name:** {meta['dataset']}")
    c1.markdown(f"**Source:** {meta['source']}")
    c1.markdown("**Samples:** 569  |  **Features:** 30 numeric")
    c2.warning(meta["limitations"])

    st.header("Methodology")
    st.markdown(
        "1. Load & clean data (missing values, duplicates).\n"
        "2. Encode target (malignant=0, benign=1).\n"
        "3. Stratified train/test split (80/20).\n"
        "4. StandardScaler + SelectKBest (ANOVA F, k=20) fit on train only.\n"
        "5. Train Random Forest, XGBoost, Gradient Boosting.\n"
        "6. Soft-voting ensemble (average predicted probabilities).\n"
        "7. Evaluate: accuracy, precision, recall, F1, confusion matrix, ROC/AUC.\n"
        "8. Explain with SHAP (global + local) and LIME (local).\n"
        "9. Stratify risk with configurable thresholds; generate PDF reports."
    )

    st.header("Feature groups")
    groups = {}
    for f in meta["all_features"]:
        key = f.split(" ")[0]
        groups.setdefault(key, []).append(f)
    for g, feats in groups.items():
        st.markdown(f"**{g.capitalize()}** ({len(feats)}): " + ", ".join(feats))


# ========================= PAGE: RISK ASSESSMENT ============================

def _input_form(bundle):
    """Render validated numeric inputs for every raw feature."""
    meta = load_feature_meta()
    # Use dataset CSV for realistic min/max/default ranges (raw feature space).
    raw = pd.read_csv(config.DATASET_PATH)
    raw = raw.drop(columns=[config.TARGET_COLUMN])
    inputs = {}
    cols = st.columns(3)
    for i, feat in enumerate(meta["all_features"]):
        mn, mx = float(raw[feat].min()), float(raw[feat].max())
        default = float(raw[feat].median())
        with cols[i % 3]:
            inputs[feat] = st.number_input(
                feat, min_value=mn, max_value=mx, value=default,
                step=(mx - mn) / 200 if mx > mn else 0.1,
                format="%.3f", key=f"inp_{feat}",
            )
    return pd.DataFrame([inputs])


def page_risk():
    st.title("Breast Cancer Risk Assessment")
    st.caption("Enter the 30 cell-nucleus measurements (mean / SE / worst).")

    bundle = load_bundle()
    raw_df = _input_form(bundle)

    c1, c2 = st.columns([1, 3])
    with c1:
        st.write("")
        predict_btn = st.button("Predict Risk", type="primary",
                                width="stretch")
    with c2:
        sample_mode = st.checkbox(
            "Or load a random test-set sample instead",
            key="risk_use_sample",
        )

    if sample_mode:
        idx = sample_picker("risk_sample")
        raw_df = get_raw_sample(idx)
        st.caption(f"Loaded raw values of test sample #{idx}.")

    if predict_btn or sample_mode:
        try:
            Xp = raw_to_preprocessed(bundle, raw_df)
        except Exception as e:
            st.error(f"Input validation failed: {e}")
            return

        ensemble = load_ensemble()
        assessment = ra.assess(ensemble, Xp)

        color = {"low": config.COLORS["success"],
                 "medium": config.COLORS["accent"],
                 "high": config.COLORS["danger"]}[assessment["risk_category"]]
        st.markdown(
            f"### Result: **{assessment['predicted_label']}** — "
            f"<span style='color:{color}'>{assessment['risk_label']}</span>",
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", assessment["predicted_label"])
        m2.metric("P(Malignant)", f"{assessment['malignant_probability']:.3f}")
        m3.metric("Risk Category", assessment["risk_label"])
        st.caption(
            f"Thresholds (configurable, not clinically validated): "
            f"low < {config.RISK_THRESHOLDS['low_max']}, "
            f"medium < {config.RISK_THRESHOLDS['medium_max']}, else high."
        )

        st.subheader("Top contributing features (SHAP)")
        rf = joblib.load(config.RF_MODEL_PATH)
        contrib = xa.shap_feature_contributions(rf, Xp, top_n=10)
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = [config.COLORS["danger"] if v > 0 else config.COLORS["success"]
                  for v in contrib["shap_value"]]
        ax.barh(contrib["feature"][::-1], contrib["shap_value"][::-1],
                color=colors[::-1])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP value (impact on P(malignant))")
        ax.set_title("Feature contributions for this prediction")
        st.pyplot(fig)
        plt.close(fig)

        st.session_state["last_assessment"] = {
            "inputs": raw_df.iloc[0].to_dict(),
            "assessment": assessment,
            "contrib": contrib.to_dict("records"),
        }


@st.cache_data
def get_raw_sample(idx: int) -> pd.DataFrame:
    """Return the RAW (unscaled) feature vector for a test sample.

    The stored split contains preprocessed rows; we invert the scaler and
    selector is lossy, so instead we recompute raw test rows deterministically.
    """
    from src.data_preprocessing import load_or_fetch_dataset, encode_target, \
        get_feature_columns, transform_preprocessor
    df = load_or_fetch_dataset()
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df = encode_target(df)
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[config.TARGET_COLUMN]
    from sklearn.model_selection import train_test_split
    _, X_test_raw, _, _ = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )
    X_test_raw = X_test_raw.reset_index(drop=True)
    return X_test_raw.iloc[[idx]]


# ========================= PAGE: MODEL COMPARISON ===========================

def page_comparison():
    st.title("Model Comparison")
    rows = ev.metric_table()
    if not rows:
        st.warning("Metrics not found — run the training pipeline first.")
        return
    df = pd.DataFrame(rows).set_index("model")
    st.dataframe(df.style.format("{:.4f}"), width="stretch")

    st.subheader("Performance chart")
    st.image(ev.metrics_bar_figure(), width="stretch")

    st.subheader("ROC curves")
    st.image(ev.roc_curve_figure(), width="stretch")
    st.caption(
        "Soft-voting ensemble averages the predicted probabilities of Random "
        "Forest, XGBoost and Gradient Boosting with equal weights "
        "(configurable in config.py)."
    )


# ========================= PAGE: MODEL PERFORMANCE ==========================

def page_performance():
    st.title("Model Performance — Detailed Evaluation")
    data = ev.load_all_metrics()

    keys = list(data.get("models", {}).keys()) + (
        ["ensemble"] if data.get("ensemble") else [])
    choice = st.selectbox("Select model", keys,
                          format_func=lambda k: ev.MODEL_DISPLAY.get(k, k))

    if choice == "ensemble":
        m = data["ensemble"]
    else:
        m = data["models"][choice]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy']:.4f}")
    c2.metric("Precision", f"{m['precision_malignant']:.4f}")
    c3.metric("Recall", f"{m['recall_malignant']:.4f}")
    c4.metric("F1-Score", f"{m['f1_malignant']:.4f}")
    c5.metric("AUC", f"{m['auc']:.4f}")

    st.subheader("Confusion Matrix")
    st.image(ev.confusion_matrix_figure(choice), width="stretch")

    st.subheader("ROC Curve")
    roc = m["roc_curve"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(roc["fpr"], roc["tpr"], label=f"{choice} (AUC={m['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC — {ev.MODEL_DISPLAY.get(choice, choice)}")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification report (malignant class focus)")
    rep = m.get("classification_report", {})
    rep_df = pd.DataFrame(rep).T
    st.dataframe(rep_df.style.format("{:.3f}"), width="stretch")

    st.caption(
        "Metrics are computed on a held-out stratified test set "
        "(20% of 569 samples). Scaler and feature selector were fit on the "
        "training fold only to prevent data leakage."
    )


# ========================= PAGE: SHAP EXPLANATION ===========================

def page_shap():
    st.title("SHAP Explainability")
    st.write(
        "SHAP (SHapley Additive exPlanations) attributes each prediction to "
        "individual features. Explanations below are computed with TreeSHAP "
        "on the Random Forest base learner (exact and fast for tree ensembles)."
    )

    tab1, tab2, tab3 = st.tabs(["Global Importance", "Single Prediction",
                                "Feature Contributions"])

    with tab1:
        st.subheader("Global feature importance (beeswarm)")
        st.image(xa.shap_global_summary_png(), width="stretch")
        st.caption(
            "Each dot is a sample; position = SHAP value, colour = feature "
            "value (red = high, blue = low). Features are ranked by mean |SHAP|."
        )

    with tab2:
        st.subheader("Force plot for a single test sample")
        idx = sample_picker("shap_sample")
        data = load_split()
        X_test = data["test"][0]
        row = X_test.iloc[[idx]]
        rf = joblib.load(config.RF_MODEL_PATH)
        png = xa.shap_force_png(rf, row)
        st.image(png, width="stretch")
        y_test = data["test"][1]
        st.caption(f"Sample #{idx} — actual label: "
                   f"{'Malignant' if y_test.iloc[idx] == 0 else 'Benign'}")

    with tab3:
        st.subheader("Top SHAP contributors for a test sample")
        idx = sample_picker("shap_contrib_sample")
        data = load_split()
        row = data["test"][0].iloc[[idx]]
        rf = joblib.load(config.RF_MODEL_PATH)
        contrib = xa.shap_feature_contributions(rf, row, top_n=12)
        fig, ax = plt.subplots(figsize=(8, 5))
        vals = contrib["shap_value"].values
        ax.barh(contrib["feature"].values[::-1], vals[::-1],
                color=[config.COLORS["danger"] if v > 0 else config.COLORS["success"]
                       for v in vals[::-1]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP value")
        ax.set_title("Feature contributions (positive → higher P(malignant))")
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(contrib[["feature", "shap_value", "feature_value"]]
                     .style.format({"shap_value": "{:+.4f}",
                                    "feature_value": "{:.3f}"}),
                     width="stretch")


# ========================= PAGE: LIME EXPLANATION ===========================

def page_lime():
    st.title("LIME Explainability")
    st.write(
        "LIME (Local Interpretable Model-agnostic Explanations) fits a simple "
        "surrogate model around a single prediction to show which features "
        "push the ensemble toward malignant vs benign."
    )

    idx = sample_picker("lime_sample")
    data = load_split()
    X_test = data["test"][0]
    row = X_test.iloc[[idx]]

    with st.spinner("Computing LIME explanation (sampling local neighbourhood)…"):
        exp = xa.lime_explain_row(row, num_features=12, num_samples=5000)

    y_test = data["test"][1]
    actual = "Malignant" if y_test.iloc[idx] == 0 else "Benign"
    st.caption(f"Sample #{idx} — actual label: {actual}")

    contrib = xa.lime_feature_table(exp, class_id=0)
    if not contrib.empty:
        st.subheader("Feature contributions (Malignant class)")
        st.dataframe(
            contrib.style.format({"weight": "{:+.4f}"}),
            width="stretch",
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        top = contrib.head(12)
        ax.barh(top["feature"].values[::-1], top["weight"].values[::-1],
                color=[config.COLORS["danger"] if w > 0 else config.COLORS["success"]
                       for w in top["weight"].values[::-1]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("LIME weight")
        ax.set_title("Local explanation — ensemble P(malignant)")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Full LIME report")
    st.components.v1.html(xa.lime_html(exp), height=600, scrolling=True)


# ========================= PAGE: RISK REPORT ================================

def page_report():
    st.title("Patient Risk Report")
    st.caption("Generate a downloadable PDF report for an assessment.")

    if "last_assessment" not in st.session_state:
        st.info("Run a prediction on the **Risk Assessment** page first "
                "(sidebar → Risk Assessment), then return here to generate "
                "a PDF report.")
        return

    la = st.session_state["last_assessment"]
    assessment = la["assessment"]
    inputs = la["inputs"]

    st.subheader("Assessment summary")
    st.json({
        "predicted_class": assessment["predicted_label"],
        "malignant_probability": round(assessment["malignant_probability"], 4),
        "risk_category": assessment["risk_label"],
    })

    ref = st.text_input("Patient reference ID (anonymous)",
                        value="PT-0001", max_chars=40)
    explanation = (
        f"The ensemble estimated P(malignant) = "
        f"{assessment['malignant_probability']:.3f}, placing this case in the "
        f"{assessment['risk_label']} category under the configurable "
        f"thresholds (low<{config.RISK_THRESHOLDS['low_max']}, "
        f"medium<{config.RISK_THRESHOLDS['medium_max']}). Top SHAP contributors "
        "are listed in the report."
    )
    pdf = rg.build_report(ref, inputs, assessment,
                          contributions=la.get("contrib"),
                          explanation_text=explanation)
    st.download_button(
        "Download PDF Report",
        data=pdf,
        file_name=f"risk_report_{ref}.pdf",
        mime="application/pdf",
    )

    st.subheader("Plain-text summary")
    st.code(
        f"Patient: {ref}\n"
        f"Predicted: {assessment['predicted_label']}\n"
        f"P(malignant): {assessment['malignant_probability']:.3f}\n"
        f"Risk: {assessment['risk_label']}\n\n{config.DISCLAIMER}",
        language="text",
    )


# ========================= PAGE: ABOUT ======================================

def page_about():
    st.title("About the Project")
    st.markdown(
        "**Title:** Explainable AI-Based Clinical Decision Support System for "
        "Early Breast Cancer Risk Assessment Using Ensemble Machine Learning.\n\n"
        "**Stack:** Python · scikit-learn · XGBoost · SHAP · LIME · "
        "Streamlit · ReportLab · Joblib.\n\n"
        "**Models:** Random Forest, XGBoost, Gradient Boosting → "
        "soft-voting ensemble.\n\n"
        "### Safety notice\n" + config.DISCLAIMER + "\n\n"
        "### Reproduce\n```\n"
        "python -m src.data_preprocessing\n"
        "python -m src.train_models\n"
        "python -m src.ensemble\n"
        "streamlit run app.py\n```"
    )


# ============================== NAVIGATION ==================================

pg = st.navigation([
    st.Page(page_home, title="Home", icon="🏠"),
    st.Page(page_overview, title="Project Overview", icon="📋"),
    st.Page(page_risk, title="Risk Assessment", icon="🩺"),
    st.Page(page_comparison, title="Model Comparison", icon="📊"),
    st.Page(page_shap, title="SHAP Explainability", icon="🔍"),
    st.Page(page_lime, title="LIME Explainability", icon="🧪"),
    st.Page(page_performance, title="Model Performance", icon="📈"),
    st.Page(page_report, title="Patient Risk Report", icon="📄"),
    st.Page(page_about, title="About Project", icon="ℹ️"),
])
pg.run()
