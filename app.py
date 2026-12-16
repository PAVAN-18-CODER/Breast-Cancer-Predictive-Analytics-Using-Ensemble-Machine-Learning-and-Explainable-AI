"""Streamlit frontend for the Breast Cancer Predictive Analytics project.

Run:  streamlit run app.py
"""
from __future__ import annotations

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
from src import ensemble as ens
from src import evaluation as ev
from src import explainability as xa
from src import report_generation as rg
from src import risk_assessment as ra
from src.train_models import malignant_proba

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------ shared resources ----------------------------

def _require_models() -> bool:
    """Check that trained artefacts exist; show a clear error if not."""
    missing = [p for p in [config.ENSEMBLE_MODEL_PATH, config.METRICS_PATH,
                           config.SPLIT_PATH, config.PREPROCESSOR_PATH]
               if not p.exists()]
    if missing:
        st.error(
            "Trained model artefacts are missing:\n\n"
            + "\n".join(f"- `{p}`" for p in missing)
            + "\n\nRun `python train.py` from the project root first."
        )
        return False
    return True


@st.cache_resource
def load_split():
    return joblib.load(config.SPLIT_PATH)


@st.cache_resource
def load_model(key: str):
    try:
        return ens.load_model(key)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()


@st.cache_resource
def load_feature_meta():
    return json.loads(config.FEATURE_NAMES_PATH.read_text())


@st.cache_data
def get_raw_sample(idx: int) -> pd.DataFrame:
    """Raw feature vector for test sample `idx` (split stores raw features)."""
    X_test, _ = load_split()["test"]
    return X_test.iloc[[idx]].reset_index(drop=True)


def sample_picker(key: str = "sample_idx") -> int:
    """Let the user pick a test-set sample for explanation pages."""
    X_test, y_test = load_split()["test"]
    labels = ["Malignant" if v == 0 else "Benign" for v in y_test]
    return st.selectbox(
        "Select a test sample",
        range(len(X_test)),
        format_func=lambda i: f"#{i} — actual: {labels[i]}",
        key=key,
    )


def safe_predict(model_key: str, X_raw: pd.DataFrame):
    """Return (malignant_prob, predicted_label) with error handling."""
    try:
        model = load_model(model_key)
        prob = float(malignant_proba(model, X_raw)[0])
        thr = ens.ensemble_threshold() if model_key == "ensemble" \
            else ens.model_threshold(model_key)
        pred = 0 if prob >= thr else 1
        return prob, pred, thr
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()


# ============================== PAGE: HOME ==================================

def page_home():
    st.title(f"🩺 {config.APP_TITLE}")
    st.caption(config.APP_TAGLINE)
    st.info(config.DISCLAIMER, icon="⚠️")

    if not _require_models():
        return
    cols = st.columns(4)
    data = ev.load_all_metrics()
    ens_m = data["models"].get("ensemble", {}).get("test", {})
    cards = [
        ("Ensemble Accuracy", f"{ens_m.get('accuracy', 0):.3f}"),
        ("Ensemble AUC", f"{ens_m.get('auc', 0):.3f}"),
        ("Ensemble F1 (Malignant)", f"{ens_m.get('f1_malignant', 0):.3f}"),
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
        "- **Model Comparison & Performance** — compare all models and the "
        "weighted soft-voting ensemble.\n"
        "- **Patient Risk Report** — download a PDF report."
    )

    st.subheader("System pipeline")
    st.code(
        "Raw measurements → Pipeline(StandardScaler → SelectKBest → clf) → "
        "RF / XGB / GB (+ LR, SVM, MLP baselines) → Weighted Soft-Voting "
        "Ensemble → Tuned threshold → Risk category → SHAP + LIME → PDF report",
        language="text",
    )


# ========================= PAGE: PROJECT OVERVIEW ===========================

def page_overview():
    st.title("Project Overview")
    meta = load_feature_meta()

    st.header("Problem Statement")
    st.write(
        "This project builds an explainable-AI clinical decision-support "
        "prototype that CLASSIFIES EXISTING samples as malignant or benign "
        "from standardised cell-nucleus measurements. It combines a weighted "
        "soft-voting ensemble (Random Forest, XGBoost, Gradient Boosting) "
        "with logistic-regression, SVM and MLP baselines, explains predictions "
        "with SHAP and LIME, and produces downloadable risk reports. It does "
        "NOT predict future cancer."
    )

    st.header("Dataset")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Name:** {meta['dataset']}")
    c1.markdown(f"**Source:** {meta['source']}")
    c1.markdown("**Samples:** 569  |  **Features:** 30 numeric")
    c2.warning(meta["limitations"])

    st.header("Methodology")
    st.markdown(
        "1. Load & clean data; encode target (malignant=0, benign=1).\n"
        "2. Stratified 80/20 train/test split (original indices preserved).\n"
        "3. Every model is a `Pipeline`: StandardScaler → SelectKBest(20) → "
        "classifier — preprocessing refit inside each CV fold (no leakage).\n"
        "4. Hyperparameters tuned with RandomizedSearchCV on train only.\n"
        "5. Stratified 5-fold CV on train → out-of-fold probabilities.\n"
        "6. Decision threshold tuned on OOF predictions (never on test).\n"
        "7. Weighted soft-voting ensemble; weights = member OOF AUC (train).\n"
        "8. Test set evaluated once; calibration curve + Brier score reported.\n"
        "9. SHAP (RF member, labelled) + LIME (full ensemble) explanations.\n"
        "10. Configurable demo risk bands + PDF reports."
    )

    st.header("Feature groups")
    groups = {}
    for f in meta["all_features"]:
        groups.setdefault(f.split(" ")[0], []).append(f)
    for g, feats in groups.items():
        st.markdown(f"**{g.capitalize()}** ({len(feats)}): " + ", ".join(feats))


# ========================= PAGE: RISK ASSESSMENT ============================

def _input_form():
    """Render validated numeric inputs for every raw feature."""
    meta = load_feature_meta()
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
    st.title("Risk Assessment")
    st.caption("Enter the 30 cell-nucleus measurements (mean / SE / worst). "
               "The model classifies this existing sample — it does not "
               "predict future cancer.")

    if not _require_models():
        return
    raw_df = _input_form()

    c1, c2 = st.columns([1, 3])
    with c1:
        st.write("")
        predict_btn = st.button("Predict Risk", type="primary",
                                width="stretch")
    with c2:
        sample_mode = st.checkbox(
            "Or load a test-set sample instead", key="risk_use_sample")

    if sample_mode:
        idx = sample_picker("risk_sample")
        raw_df = get_raw_sample(idx)
        st.caption(f"Loaded raw values of test sample #{idx}.")

    if predict_btn or sample_mode:
        prob, pred, thr = safe_predict("ensemble", raw_df)
        assessment = ra.assess(prob, pred)
        assessment["decision_threshold"] = thr

        color = {"low": config.COLORS["success"],
                 "medium": config.COLORS["accent"],
                 "high": config.COLORS["danger"]}[assessment["risk_category"]]
        st.markdown(
            f"### Result: **{assessment['predicted_label']}** — "
            f"<span style='color:{color}'>{assessment['risk_label']}</span>",
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Class", assessment["predicted_label"])
        m2.metric("P(Malignant)", f"{prob:.3f}")
        m3.metric("Risk Category", assessment["risk_label"])
        m4.metric("Decision Threshold", f"{thr:.3f}")
        st.caption(
            f"Risk bands (demo values, not clinically validated): "
            f"low < {config.RISK_THRESHOLDS['low_max']}, "
            f"medium < {config.RISK_THRESHOLDS['medium_max']}, else high. "
            "Consistency rule: malignant predictions are never 'Low' and "
            "benign predictions are never 'High'."
        )

        st.subheader("Top contributing features (SHAP — Random Forest member)")
        try:
            contrib = xa.shap_feature_contributions(raw_df, top_n=10)
            fig, ax = plt.subplots(figsize=(8, 4))
            vals = contrib["shap_value"].values
            ax.barh(contrib["feature"].values[::-1], vals[::-1],
                    color=[config.COLORS["danger"] if v > 0
                           else config.COLORS["success"] for v in vals[::-1]])
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP value (impact on P(malignant))")
            ax.set_title(xa.SHAP_SCOPE_LABEL)
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(
                contrib[["feature", "raw_value", "scaled_value",
                         "shap_value"]].style.format(
                    {"raw_value": "{:.3f}", "scaled_value": "{:.3f}",
                     "shap_value": "{:+.4f}"}),
                width="stretch")
        except Exception as e:
            st.warning(f"SHAP explanation unavailable: {e}")
            contrib = None

        st.session_state["last_assessment"] = {
            "inputs": raw_df.iloc[0].to_dict(),
            "assessment": assessment,
            "contrib": (contrib.to_dict("records")
                        if contrib is not None else None),
        }


# ========================= PAGE: MODEL COMPARISON ===========================

def page_comparison():
    st.title("Model Comparison")
    if not _require_models():
        return
    try:
        df = ev.metric_table()
    except FileNotFoundError as e:
        st.error(str(e))
        return
    display = df.drop(columns=["key"], errors="ignore")
    num_cols = display.select_dtypes(include=[np.number]).columns
    st.dataframe(display.style.format({c: "{:.4f}" for c in num_cols}),
                 width="stretch")

    info = ens.ensemble_info()
    st.caption(
        f"Ensemble: weighted soft voting over "
        f"{', '.join(info['members'])} — weights "
        f"{ {k: round(v, 3) for k, v in info['weights'].items()} } "
        f"(source: {info['weight_source']}). Baselines (LR, SVM, MLP) are "
        "shown for honest comparison."
    )

    st.subheader("Performance chart (test set)")
    st.image(ev.metrics_bar_figure(), width="stretch")

    st.subheader("ROC curves (test set)")
    st.image(ev.roc_curve_figure(), width="stretch")

    st.subheader("Calibration — ensemble")
    st.image(ev.calibration_figure("ensemble"), width="stretch")


# ========================= PAGE: MODEL PERFORMANCE ==========================

def page_performance():
    st.title("Model Performance — Detailed Evaluation")
    if not _require_models():
        return
    try:
        data = ev.load_all_metrics()
    except FileNotFoundError as e:
        st.error(str(e))
        return

    keys = list(data["models"].keys())
    choice = st.selectbox("Select model", keys,
                          format_func=lambda k: ens.MODEL_LABELS.get(k, k))
    m = data["models"][choice]
    t, cv = m["test"], m.get("cv", {})

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", f"{t['accuracy']:.4f}")
    c2.metric("Precision", f"{t['precision_malignant']:.4f}")
    c3.metric("Recall", f"{t['recall_malignant']:.4f}")
    c4.metric("F1-Score", f"{t['f1_malignant']:.4f}")
    c5.metric("AUC", f"{t['auc']:.4f}")
    c6.metric("Brier Score", f"{t['brier_score']:.4f}")

    st.caption(
        f"Decision threshold (tuned on OOF train predictions): "
        f"**{t['threshold']:.3f}**"
    )

    st.subheader("Cross-validation summary (5-fold, train set)")
    cv_rows = []
    for mk in ("accuracy", "precision", "recall", "f1", "auc"):
        s = cv.get(mk, {})
        cv_rows.append({"metric": mk, "mean": s.get("mean", np.nan),
                        "std": s.get("std", np.nan)})
    st.dataframe(pd.DataFrame(cv_rows).style.format(
        {"mean": "{:.4f}", "std": "{:.4f}"}), width="stretch")

    st.subheader("Confusion Matrix (test set)")
    st.image(ev.confusion_matrix_figure(choice), width="stretch")

    st.subheader("ROC Curve (test set)")
    roc = t["roc_curve"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(roc["fpr"], roc["tpr"],
            label=f"{ens.MODEL_LABELS.get(choice, choice)} (AUC={t['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC — {ens.MODEL_LABELS.get(choice, choice)}")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Calibration curve (test set)")
    st.image(ev.calibration_figure(choice), width="stretch")

    if choice != "ensemble" and m.get("best_params"):
        st.subheader("Selected hyperparameters")
        st.json(m["best_params"])

    st.caption(
        "Test metrics use the threshold tuned on out-of-fold training "
        "predictions. CV metrics are mean±std over 5 stratified folds with "
        "the preprocessing Pipeline inside each fold (no leakage). The test "
        "set was evaluated once, after all model/threshold selection."
    )


# ========================= PAGE: SHAP EXPLANATION ===========================

def page_shap():
    st.title("SHAP Explainability")
    st.warning(
        "**Scope:** SHAP (TreeSHAP) explains the **Random Forest base "
        "learner** inside the ensemble — exact and fast for tree ensembles. "
        "It does not explain the full soft-voting ensemble; LIME (next page) "
        "explains the ensemble itself."
    )
    if not _require_models():
        return

    tab1, tab2, tab3 = st.tabs(["Global Importance", "Single Prediction",
                                "Feature Contributions"])

    with tab1:
        st.subheader("Global feature importance (beeswarm)")
        st.image(xa.shap_global_summary_png(), width="stretch")
        st.caption(
            xa.SHAP_SCOPE_LABEL +
            ". Each dot is a sample; position = SHAP value, colour = feature "
            "value (red = high, blue = low)."
        )

    with tab2:
        st.subheader("Force plot for a single test sample")
        idx = sample_picker("shap_sample")
        row = get_raw_sample(idx)
        png = xa.shap_force_png(row)
        st.image(png, width="stretch")
        y_test = load_split()["test"][1]
        st.caption(f"Sample #{idx} — actual label: "
                   f"{'Malignant' if y_test.iloc[idx] == 0 else 'Benign'}")

    with tab3:
        st.subheader("Top SHAP contributors for a test sample")
        idx = sample_picker("shap_contrib_sample")
        row = get_raw_sample(idx)
        contrib = xa.shap_feature_contributions(row, top_n=12)
        fig, ax = plt.subplots(figsize=(8, 5))
        vals = contrib["shap_value"].values
        ax.barh(contrib["feature"].values[::-1], vals[::-1],
                color=[config.COLORS["danger"] if v > 0
                       else config.COLORS["success"] for v in vals[::-1]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP value")
        ax.set_title("Feature contributions (positive → higher P(malignant))")
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(
            contrib[["feature", "raw_value", "scaled_value", "shap_value"]]
            .style.format({"raw_value": "{:.3f}", "scaled_value": "{:.3f}",
                           "shap_value": "{:+.4f}"}),
            width="stretch")


# ========================= PAGE: LIME EXPLANATION ===========================

def page_lime():
    st.title("LIME Explainability")
    st.write(
        "LIME (Local Interpretable Model-agnostic Explanations) fits a simple "
        "surrogate model around a single prediction of the **full "
        "soft-voting ensemble** to show which raw measurements push it "
        "toward malignant vs benign. Values shown are the original "
        "(unscaled) measurements."
    )
    if not _require_models():
        return

    idx = sample_picker("lime_sample")
    row = get_raw_sample(idx)

    with st.spinner("Computing LIME explanation (sampling local neighbourhood)…"):
        try:
            exp = xa.lime_explain_row(row, num_features=12, num_samples=5000)
        except Exception as e:
            st.error(f"LIME explanation failed: {e}")
            return

    y_test = load_split()["test"][1]
    actual = "Malignant" if y_test.iloc[idx] == 0 else "Benign"
    st.caption(f"Sample #{idx} — actual label: {actual}")

    contrib = xa.lime_feature_table(exp, class_id=0)
    if not contrib.empty:
        st.subheader("Feature contributions (Malignant class)")
        raw_vals = row.iloc[0]
        contrib["raw_value"] = [
            float(raw_vals[f]) if f in raw_vals.index else np.nan
            for f in contrib["feature"]
        ]
        st.dataframe(
            contrib.style.format({"weight": "{:+.4f}",
                                  "raw_value": "{:.3f}"}),
            width="stretch",
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        top = contrib.head(12)
        ax.barh(top["feature"].values[::-1], top["weight"].values[::-1],
                color=[config.COLORS["danger"] if w > 0
                       else config.COLORS["success"]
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
        "malignant_probability":
            round(assessment["malignant_probability"], 4),
        "risk_category": assessment["risk_label"],
        "decision_threshold": assessment.get("decision_threshold"),
    })

    ref = st.text_input("Patient reference ID (anonymous)",
                        value="PT-0001", max_chars=40)
    explanation = (
        f"The soft-voting ensemble estimated P(malignant) = "
        f"{assessment['malignant_probability']:.3f} (decision threshold "
        f"{assessment.get('decision_threshold', 0.5):.3f}), classifying this "
        f"sample as {assessment['predicted_label']} with "
        f"{assessment['risk_label']} under the configurable demo thresholds. "
        "Top SHAP contributors (Random Forest member) are listed."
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
        f"**Title:** {config.APP_TITLE}\n\n"
        "**Python:** 3.14 (see requirements.txt — all versions pinned)\n\n"
        "**Stack:** scikit-learn · XGBoost · SHAP · LIME · Streamlit · "
        "ReportLab · Joblib · pytest.\n\n"
        "**Models:** Random Forest, XGBoost, Gradient Boosting (weighted "
        "soft-voting ensemble) + Logistic Regression, SVM and MLP baselines.\n\n"
        "**Validation:** stratified 5-fold CV (preprocessing inside each "
        "fold), hyperparameter + threshold tuning on train folds only, "
        "calibration curve + Brier score.\n\n"
        "### Safety notice\n" + config.DISCLAIMER + "\n\n"
        "### Reproduce\n```\n"
        "pip install -r requirements.txt\n"
        "python train.py\n"
        "python -m pytest\n"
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
