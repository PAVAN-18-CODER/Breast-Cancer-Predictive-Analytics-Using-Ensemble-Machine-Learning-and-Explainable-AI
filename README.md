# Explainable AI-Based Clinical Decision Support System for Early Breast Cancer Risk Assessment Using Ensemble Machine Learning

**B.Tech Final-Year Project — AI / Machine Learning / Healthcare Analytics / Explainable AI**

> ⚠️ **Medical disclaimer:** This is an academic research prototype. All
> predictions are experimental, produced by ML models trained on a public
> research dataset, and are **not clinically validated**. They must **not** be
> used for diagnosis, treatment decisions, or patient management. Consult a
> qualified healthcare professional for any medical concern.

---

## 1. Abstract

This project presents an explainable-AI clinical decision-support prototype
that estimates breast-cancer risk from cell-nucleus measurements using an
ensemble of three tree-based classifiers — Random Forest, XGBoost and Gradient
Boosting — combined through soft voting. Predictions are explained with SHAP
(global and local feature attributions) and LIME (local surrogate
explanations), stratified into configurable Low / Medium / High risk bands,
and delivered through a multi-page Streamlit dashboard with downloadable PDF
risk reports.

## 2. Problem Statement

Breast cancer remains one of the leading causes of cancer-related mortality.
Machine-learning models can reach high accuracy on benchmark datasets, but in
healthcare a prediction without an explanation is difficult to trust. This
project addresses two problems simultaneously:

1. **Prediction:** estimate malignancy risk from standardised
   fine-needle-aspirate image features.
2. **Explainability:** show *which* measurements drive each prediction, using
   two complementary XAI techniques (SHAP and LIME).

## 3. Objectives

- Build a reproducible ML pipeline on a real, publicly available dataset.
- Train and fairly compare three independent classifiers.
- Combine them in a soft-voting ensemble and demonstrate its performance.
- Evaluate with accuracy, precision, recall, F1, confusion matrix, ROC/AUC.
- Provide global and per-patient explanations (SHAP + LIME).
- Stratify outputs into configurable risk categories.
- Deliver a professional, interactive Streamlit dashboard with PDF reports.

## 4. Existing System

Traditional breast-cancer assessment relies on manual interpretation of
histopathology/cytology images by specialists — accurate but time-consuming
and dependent on expert availability. Early black-box CAD systems produced a
malignancy score without explaining which findings mattered.

## 5. Proposed System

An end-to-end pipeline:

```
Raw measurements → Clean/Encode → Stratified Split →
StandardScaler + SelectKBest(20) → RF / XGB / GB →
Soft-Voting Ensemble → Metrics + ROC →
SHAP + LIME explanations → Risk category → PDF report → Streamlit UI
```

## 6. System Architecture

![System architecture](assets/architecture.png)

## 7. Data Flow

![Data flow](assets/data_flow.png)

## 8. Model Workflow

![Model workflow](assets/model_workflow.png)

## 9. Technologies Used

| Layer | Technology |
|---|---|
| Language | Python 3.14 |
| Data / ML | NumPy, Pandas, scikit-learn, XGBoost |
| Explainability | SHAP (TreeSHAP), LIME |
| Visualisation | Matplotlib, Seaborn |
| Frontend | Streamlit |
| Reporting | ReportLab (PDF) |
| Serialisation | Joblib |
| Testing | pytest, Streamlit AppTest |

## 10. Dataset Description

**Wisconsin Diagnostic Breast Cancer** (UCI Machine Learning Repository,
bundled with scikit-learn). Saved locally as `data/dataset.csv`.

- **Samples:** 569 (212 malignant, 357 benign)
- **Features:** 30 numeric measurements computed from digitized
  fine-needle-aspirate images — for each of 10 cell-nucleus characteristics
  (*radius, texture, perimeter, area, smoothness, compactness, concavity,
  concave points, symmetry, fractal dimension*) three statistics are provided:
  **mean**, **standard error**, and **worst** (largest) value.
- **Target:** `malignant` (encoded 0) / `benign` (encoded 1).

### Dataset limitations (important)

The dataset contains **only image-derived measurements**. It has **no**
demographic, clinical-history, or lifestyle attributes (no age, family
history, hormone use, etc.). It is also a small, curated research dataset —
results do not imply clinical readiness. Feature selection keeps the top-20
features by ANOVA F-score.

## 11. Methodology

1. **Collection:** load `data/dataset.csv` (auto-fetched from scikit-learn on
   first run if missing).
2. **Cleaning:** drop missing values and duplicates (none present — verified).
3. **Encoding:** target mapped to 0/1.
4. **Split:** stratified 80/20 train/test split (455 / 114).
5. **Preprocessing:** `StandardScaler` + `SelectKBest(f_classif, k=20)` —
   **fit on the training fold only** to prevent data leakage.
6. **Models:** RandomForest (300 trees), XGBoost (300 rounds, lr 0.05,
   depth 4), GradientBoosting (300 rounds, lr 0.05, depth 3).
7. **Ensemble:** soft voting — unweighted mean of the three
   `predict_proba` outputs (weights configurable in `config.py`).
8. **Evaluation:** accuracy, precision, recall, F1 (malignant class),
   confusion matrix, ROC curve, AUC.
9. **Explainability:**
   - **SHAP:** TreeSHAP on the RF member — beeswarm summary (global),
     force plot and per-feature contributions (local).
   - **LIME:** `LimeTabularExplainer` on scaled training data explaining the
     **ensemble's** malignant probability for individual samples.
10. **Risk stratification:** P(malignant) mapped to Low / Medium / High via
    configurable thresholds (`config.py` → `RISK_THRESHOLDS`). These are
    **demo cut-offs, not clinically validated**.
11. **Reporting:** ReportLab PDF containing patient reference ID, inputs,
    prediction, probability, risk category, SHAP contributors, explanation,
    timestamp and medical disclaimer.

## 12. Algorithms

- **Random Forest** — bagged ensemble of decision trees with Gini splits.
- **XGBoost** — gradient-boosted trees with regularisation.
- **Gradient Boosting** — sequential additive trees on log-loss.
- **Soft Voting** — probability averaging across the three learners.
- **SelectKBest (ANOVA F)** — univariate feature selection.
- **StandardScaler** — zero-mean/unit-variance scaling.
- **SHAP / TreeSHAP** — Shapley-value feature attribution.
- **LIME** — local interpretable surrogate modelling.

## 13. Implementation Steps

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess data (creates data/dataset.csv, artifacts/)
python -m src.data_preprocessing

# 3. Train RF / XGBoost / Gradient Boosting -> models/*.pkl + metrics.json
python -m src.train_models

# 4. Train soft-voting ensemble -> models/ensemble_model.pkl
python -m src.ensemble

# 5. Run the dashboard
streamlit run app.py
```

## 14. Results (actual experiments)

Held-out stratified test set: **114 samples** (preprocessing leakage-free:
scaler/selector fit on train fold only).

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Random Forest | 0.9561 | 0.9512 | 0.9286 | 0.9398 | 0.9927 |
| XGBoost | 0.9474 | 0.9500 | 0.9048 | 0.9268 | 0.9954 |
| Gradient Boosting | 0.9561 | 0.9512 | 0.9286 | 0.9398 | 0.9937 |
| **Ensemble (soft voting)** | **0.9561** | **0.9512** | **0.9286** | **0.9398** | **0.9947** |

![Model comparison](assets/model_comparison.png)
![ROC curves](assets/roc_curves.png)
![Confusion matrix — ensemble](assets/confusion_ensemble.png)

The ensemble matches the best individual models on accuracy/F1 and achieves a
competitive AUC (0.9947), demonstrating that probability averaging preserves —
and slightly stabilises — discriminative performance while reducing variance.

## 15. Project Structure

```
breast-cancer-xai/
├── app.py                     # Streamlit app (9 pages via st.navigation)
├── config.py                  # paths, thresholds, palette, dataset info
├── requirements.txt
├── README.md
├── data/dataset.csv           # Wisconsin Breast Cancer dataset
├── models/                    # joblib-serialised trained models
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── gradient_boosting.pkl
│   └── ensemble_model.pkl
├── artifacts/                 # preprocessor, split, metrics, feature names
├── src/
│   ├── data_preprocessing.py
│   ├── train_models.py
│   ├── ensemble.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── risk_assessment.py
│   └── report_generation.py
├── tests/
│   ├── test_pipeline.py       # 11 pytest tests
│   └── smoke_pages.py         # renders every dashboard page
├── reports/                   # generated PDFs
└── assets/                    # diagrams & evaluation figures
```

## 16. Dashboard Pages

1. **Home** — headline metrics and pipeline overview.
2. **Project Overview** — problem, dataset, methodology, features.
3. **Risk Assessment** — 30 validated numeric inputs (or load a test sample)
   → prediction, probability, risk band, SHAP contribution chart.
4. **Model Comparison** — metric table, grouped bar chart, ROC overlay.
5. **SHAP Explainability** — beeswarm, force plot, contribution table.
6. **LIME Explainability** — local weights, bar chart, full LIME report.
7. **Model Performance** — per-model metrics, confusion matrix, ROC,
   classification report.
8. **Patient Risk Report** — PDF download with disclaimer.
9. **About Project** — stack, safety notice, reproduction commands.

## 17. Testing

```bash
python -m pytest tests/ -q
```

11 automated tests cover dataset loading, cleaning, encoding, transform
shapes, leakage-free split sizes, model loading/prediction shapes, ensemble
loading, metrics sanity, risk categories, assessment output and PDF
generation. `tests/smoke_pages.py` renders every Streamlit page inside
`streamlit.testing.v1.AppTest`; `tests/smoke_predict.py` additionally clicks
the *Predict Risk* button end-to-end.

## 18. Screenshots

Run `streamlit run app.py` and capture the dashboard pages for your report.
The home dashboard, risk-assessment form, SHAP/LIME pages and PDF download
have all been verified end-to-end (AppTest + live browser session).

## 19. Known Limitations

- Dataset has only image-derived features — no demographics/lifestyle data.
- Small dataset (569 samples); results are research-grade, not clinical.
- Risk thresholds are configurable demo values, **not** clinically validated.
- SHAP explanations use the RF member (exact TreeSHAP); LIME explains the
  full ensemble via a local surrogate.
- LIME explanations are stochastic (sampling-based); results vary slightly
  between runs.
- Single-user prototype; no authentication or database persistence.

## 21. Future Enhancements

- Integrate clinical/lifestyle features (age, family history, BI-RADS).
- Cross-validation + calibration analysis; threshold tuning with clinical
  input.
- SHAP for the full ensemble (e.g., interventional perturbation).
- Persistent patient-record store (SQLite) with anonymised IDs.
- External clinical validation study before any real-world use.

## 22. How to Run

```bash
pip install -r requirements.txt
python -m src.data_preprocessing
python -m src.train_models
python -m src.ensemble
streamlit run app.py
# open http://localhost:8501
```

Model artefacts (`models/*.pkl`, `artifacts/*`) are already trained and
committed-ready; the dashboard works immediately after `streamlit run app.py`.
