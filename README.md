# Breast Cancer Predictive Analytics Using Ensemble Machine Learning and Explainable AI

**B.Tech Final-Year Project — AI / Machine Learning / Healthcare Analytics / Explainable AI**

> ⚠️ **Medical disclaimer:** This is an academic research prototype. The model
> **classifies existing samples** as malignant or benign from cell-nucleus
> image measurements; it **does not predict future cancer** and is **not
> clinically validated**. It must not be used for medical diagnosis, treatment
> decisions, or patient management. Consult a qualified healthcare
> professional for any medical concern.

---

## 1. Abstract

This project presents an explainable-AI clinical decision-support prototype
that classifies existing breast-mass samples as malignant or benign using a
weighted soft-voting ensemble of Random Forest, XGBoost and Gradient Boosting,
benchmarked against Logistic Regression, SVM and MLP baselines. The pipeline
uses leakage-free stratified 5-fold cross-validation (preprocessing inside
each fold), hyperparameter and decision-threshold tuning on training folds
only, and reports calibration (Brier score + reliability curve). Predictions
are explained with SHAP (Random Forest member, clearly labelled) and LIME
(full ensemble), stratified into configurable demo risk bands, and delivered
through a multi-page Streamlit dashboard with downloadable PDF risk reports.

## 2. Problem Statement

Black-box ML models can reach high accuracy on benchmark datasets, but in
healthcare a prediction without an explanation is hard to trust. This project
addresses prediction **and** explainability — while being explicit that the
system classifies existing samples and does not predict future cancer.

## 3. Objectives

- Reproducible, pinned-dependency pipeline (`requirements.txt`, `train.py`).
- Leakage-free modelling: preprocessing Pipeline inside every CV fold.
- Honest comparison of ensemble vs. individual models **and baselines**.
- Threshold + hyperparameter selection on training folds only.
- SHAP + LIME explanations with correct scope labelling.
- Interactive dashboard + PDF reports + automated tests.

## 4. Existing System

Manual interpretation of cytology/histopathology images by specialists —
accurate but time-consuming and expert-dependent.

## 5. Proposed System

```
Raw measurements → Pipeline(StandardScaler → SelectKBest(20) → clf)
  → RF / XGB / GB  (+ LR, SVM, MLP baselines)
  → Weighted soft-voting ensemble (weights = member OOF AUC, train only)
  → Tuned decision threshold → Calibration → SHAP + LIME → Risk band → PDF
```

## 6. System Architecture

![System architecture](assets/architecture.png)

## 7. Data Flow

![Data flow](assets/data_flow.png)

## 8. Model Workflow

![Model workflow](assets/model_workflow.png)

## 9. Technologies Used

| Layer | Technology (pinned) |
|---|---|
| Language | **Python 3.14.3** |
| Data / ML | NumPy 2.4.4, Pandas 3.0.2, scikit-learn **1.8.0**, XGBoost 3.4.1 |
| Explainability | SHAP 0.54.1, LIME 0.2.0.1 |
| Visualisation | Matplotlib 3.11.2, Seaborn 0.13.2 |
| Frontend | Streamlit 1.68.0 |
| Reporting | ReportLab 5.1.3 |
| Serialisation | Joblib 1.5.3 |
| Testing | pytest 9.0.2, Streamlit AppTest |

> **Reproducibility note:** `scikit-learn` is pinned to **1.8.0**. Models
> pickled under 1.8.x fail to load on 1.9.x — always install from
> `requirements.txt` and retrain with `python train.py` if versions differ.

## 10. Dataset Description

**Wisconsin Diagnostic Breast Cancer** (UCI ML Repository, via
scikit-learn). Local copy: `data/dataset.csv`.

- **Samples:** 569 (212 malignant, 357 benign)
- **Features:** 30 numeric measurements from digitized fine-needle-aspirate
  images — mean / standard-error / worst values of 10 cell-nucleus
  characteristics.
- **Target:** `malignant` (0) / `benign` (1).

### Limitations

Only image-derived measurements — **no** demographic, clinical-history or
lifestyle attributes. Small curated research dataset; results are
research-grade, not clinical. Feature selection keeps top-20 by ANOVA F.

## 11. Methodology

1. Load & clean (missing values, duplicates — none present).
2. Encode target; stratified 80/20 split; original row indices preserved.
3. **Model = Pipeline**: `StandardScaler → SelectKBest(f_classif, k=20) →
   classifier`, so scaler/selector are refit inside every CV fold — **no
   leakage**.
4. `RandomizedSearchCV` (3-fold, ROC-AUC) tunes hyperparameters on train only.
5. 5-fold stratified CV on train → out-of-fold (OOF) malignant probabilities.
6. Decision threshold tuned on OOF predictions (F1 for malignant class).
7. Ensemble = weighted soft voting over RF/XGB/GB; weights ∝ member OOF AUC
   computed on **training folds only** (`USE_PERFORMANCE_WEIGHTS` now fixed —
   previously it incorrectly used test AUC).
8. Test set evaluated **once**, after all selection; calibration curve and
   Brier score reported.
9. SHAP explains the **RF member** (labelled on every chart); LIME explains
   the **full ensemble** on raw features.
10. Configurable demo risk bands with a class-consistency rule; PDF reports.

## 12. Algorithms

Random Forest · XGBoost · Gradient Boosting · Logistic Regression ·
SVM (RBF, Platt-scaled probabilities) · MLP · Weighted soft voting ·
SelectKBest (ANOVA F) · StandardScaler · Stratified k-fold CV ·
RandomizedSearchCV · SHAP/TreeSHAP · LIME · calibration/Brier.

## 13. Implementation Steps

```bash
# Python 3.14.3 required
pip install -r requirements.txt

# One-command clean retrain (preprocess + tune + CV + ensemble + metrics)
python train.py

# Or step by step:
python -m src.data_preprocessing
python -m src.train_models

# Test
python -m pytest
python tests/smoke_pages.py        # AppTest render check for all pages

# Run
streamlit run app.py
```

## 14. Results (actual experiments — generated from artifacts/metrics.json)

Held-out stratified test set: **114 samples**. Thresholds tuned on OOF
training predictions. CV = mean±std over 5 stratified folds.

| Model | Accuracy | Precision | Recall | F1 | AUC | Brier | Threshold | CV Acc (mean±std) |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.9474 | 0.9286 | 0.9286 | 0.9286 | 0.9929 | 0.0327 | 0.440 | 0.9582±0.0189 |
| XGBoost | 0.9386 | 0.9268 | 0.9048 | 0.9157 | 0.9950 | 0.0317 | 0.485 | 0.9736±0.0164 |
| Gradient Boosting | 0.9561 | 0.9744 | 0.9048 | 0.9383 | 0.9944 | 0.0356 | 0.590 | 0.9604±0.0149 |
| Logistic Regression (baseline) | 0.9474 | 0.8913 | 0.9762 | 0.9318 | 0.9944 | 0.0252 | 0.335 | 0.9758±0.0082 |
| SVM (baseline) | **0.9649** | 0.9524 | 0.9524 | **0.9524** | 0.9944 | 0.0292 | 0.765 | 0.9692±0.0082 |
| MLP (baseline) | 0.9386 | 0.8889 | 0.9524 | 0.9195 | 0.9904 | 0.0579 | 0.380 | 0.9319±0.0306 |
| **Soft-Voting Ensemble** | 0.9474 | 0.9286 | 0.9286 | 0.9286 | 0.9947 | 0.0310 | 0.340 | 0.9626±0.0149 |

**Honest observation:** on this small test set the SVM baseline achieves the
highest accuracy/F1 (0.9649/0.9524), slightly ahead of the ensemble
(0.9474/0.9286). The ensemble remains competitive on AUC (0.9947, second
only to XGBoost's 0.9950) and — unlike a single model — averages member
probabilities, which typically improves probability calibration and reduces
variance on larger data. Ensemble weights (from OOF train AUC):
rf=0.333, xgb=0.334, gb=0.333.

![Model comparison](assets/model_comparison.png)
![ROC curves](assets/roc_curves.png)
![Confusion matrix — ensemble](assets/confusion_ensemble.png)
![Calibration — ensemble](assets/calibration_ensemble.png)

## 15. Project Structure

```
breast-cancer-xai/
├── app.py                     # Streamlit app (9 pages, sidebar nav)
├── train.py                   # one-command retrain
├── config.py                  # paths, params, thresholds, palette, title
├── requirements.txt           # fully pinned versions
├── pytest.ini
├── data/dataset.csv
├── models/                    # rf, xgb, gb, lr, svc, mlp, ensemble (.pkl)
├── artifacts/                 # preprocessor, split(+indices), metrics,
│                              # thresholds, ensemble_info, feature_names
├── src/
│   ├── data_preprocessing.py
│   ├── train_models.py        # pipelines, CV, tuning, calibration
│   ├── ensemble.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── risk_assessment.py
│   └── report_generation.py
├── tests/
│   ├── test_pipeline.py       # 21 unit/integration tests
│   └── smoke_pages.py         # AppTest render check for every page
├── reports/  assets/  README.md
```

## 16. Dashboard Pages

Home · Project Overview · Risk Assessment · Model Comparison · SHAP ·
LIME · Model Performance (incl. CV summary + calibration) · Patient Risk
Report (PDF) · About.

## 17. Testing

```bash
python -m pytest            # 22 tests incl. AppTest page smoke test
python tests/smoke_pages.py # standalone AppTest run from project root
```

Coverage: dataset loading/cleaning/encoding, transform shapes,
**index-disjoint train/test split**, all model pipelines predict on raw
features, helpful error on missing artefacts, metrics sanity, OOF-derived
ensemble weights, thresholds, risk categories + class-consistency rule, SHAP
(raw+scaled values shown), LIME, PDF generation, and a full AppTest render of
every dashboard page.

## 18. Screenshots

Run `streamlit run app.py` and capture the pages for your report. All pages
verified via AppTest and a live browser session.

## 19. Known Limitations

- Image-only features; no demographics/lifestyle data.
- Small dataset (569); SVM baseline edges out the ensemble on this test set.
- Risk bands are configurable **demo** values, not clinically validated.
- SHAP explains the RF member only (labelled); LIME explains the ensemble.
- LIME is stochastic; single-user prototype, no auth/DB.

## 20. Future Enhancements

- Clinical/lifestyle features; larger cohorts; calibration-aware thresholding.
- SHAP for the full ensemble; persistent anonymised records (SQLite).
- External clinical validation before any real-world use.

## 21. How to Run

```bash
pip install -r requirements.txt   # Python 3.14.3
python train.py                   # ~1–2 min: preprocess + train + ensemble
python -m pytest                  # 22 tests
streamlit run app.py              # http://localhost:8501
```
