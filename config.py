"""Central configuration for the Breast Cancer XAI CDSS project."""
from pathlib import Path

# --- Paths -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"

DATASET_PATH = DATA_DIR / "dataset.csv"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
TRAIN_TEST_SPLIT_PATH = ARTIFACTS_DIR / "train_test_indices.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "feature_names.json"

RF_MODEL_PATH = MODELS_DIR / "random_forest.pkl"
XGB_MODEL_PATH = MODELS_DIR / "xgboost.pkl"
GB_MODEL_PATH = MODELS_DIR / "gradient_boosting.pkl"
ENSEMBLE_MODEL_PATH = MODELS_DIR / "ensemble_model.pkl"

for _p in (DATA_DIR, MODELS_DIR, ARTIFACTS_DIR, REPORTS_DIR, ASSETS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --- Dataset ---------------------------------------------------------------
# Wisconsin Diagnostic Breast Cancer dataset (UCI ML Repository, via scikit-learn).
# 569 instances, 30 numeric features derived from digitized fine-needle aspirate
# images of breast masses. Target: 0 = malignant, 1 = benign.
TARGET_COLUMN = "target"
POSITIVE_CLASS = 0          # malignant (index in classes_ order handled dynamically)
CLASS_NAMES = {0: "Malignant", 1: "Benign"}
DATASET_NAME = "Wisconsin Diagnostic Breast Cancer"
DATASET_SOURCE = "UCI Machine Learning Repository (bundled with scikit-learn)"
DATASET_LIMITATIONS = (
    "This dataset contains only image-derived cell-nucleus measurements. It has "
    "no demographic, clinical-history, or lifestyle attributes (e.g., age, family "
    "history, hormonal factors). Therefore this system is a research prototype and "
    "is not a clinical diagnostic tool."
)

# --- Preprocessing ----------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42
SCALER_NAME = "standard"
# Feature selection: keep the top-K features ranked by ANOVA F-value.
# Set to None to keep all features.
SELECT_K_BEST = 20

# --- Ensemble ---------------------------------------------------------------
# Soft voting: average predicted probabilities of the three base learners.
ENSEMBLE_WEIGHTS = {"rf": 1.0, "xgb": 1.0, "gb": 1.0}
# Optional per-model accuracy-based weighting can be enabled after evaluation.
USE_PERFORMANCE_WEIGHTS = False

# --- Risk stratification ----------------------------------------------------
# These are CONFIGURABLE, model-estimated probability thresholds for demo
# purposes only. They are NOT clinically validated cut-offs.
RISK_THRESHOLDS = {"low_max": 0.40, "medium_max": 0.70}
RISK_LABELS = {"low": "Low Risk", "medium": "Medium Risk", "high": "High Risk"}

# Class index treated as the "positive" (malignant) class in metrics/explanations.
# Resolved dynamically after training; default assumes classes_ sorted ascending.

# --- App ---------------------------------------------------------------------
APP_TITLE = "Breast Cancer XAI-CDSS"
APP_TAGLINE = "Explainable AI Clinical Decision Support — Research Prototype"
DISCLAIMER = (
    "This application is an academic research prototype. Predictions are generated "
    "by machine learning models trained on the Wisconsin Diagnostic Breast Cancer "
    "dataset and are NOT clinically validated. They must not be used for medical "
    "diagnosis, treatment decisions, or patient management. Always consult a "
    "qualified healthcare professional."
)

# Healthcare-themed palette
COLORS = {
    "primary": "#0E7C7B",      # teal
    "secondary": "#E4572E",    # coral
    "accent": "#F3B562",       # amber
    "bg": "#F7FAFA",
    "text": "#173F3E",
    "danger": "#C13B3B",
    "success": "#2E7D5B",
}
