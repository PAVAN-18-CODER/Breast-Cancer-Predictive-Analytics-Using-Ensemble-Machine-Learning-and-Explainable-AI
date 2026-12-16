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
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"   # sklearn Pipeline
SPLIT_PATH = ARTIFACTS_DIR / "split.joblib"                # raw train/test + indices
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "feature_names.json"
THRESHOLDS_PATH = ARTIFACTS_DIR / "thresholds.json"
ENSEMBLE_INFO_PATH = ARTIFACTS_DIR / "ensemble_info.json"

RF_MODEL_PATH = MODELS_DIR / "random_forest.pkl"
XGB_MODEL_PATH = MODELS_DIR / "xgboost.pkl"
GB_MODEL_PATH = MODELS_DIR / "gradient_boosting.pkl"
LR_MODEL_PATH = MODELS_DIR / "logistic_regression.pkl"
SVC_MODEL_PATH = MODELS_DIR / "svm.pkl"
MLP_MODEL_PATH = MODELS_DIR / "mlp.pkl"
ENSEMBLE_MODEL_PATH = MODELS_DIR / "ensemble_model.pkl"

for _p in (DATA_DIR, MODELS_DIR, ARTIFACTS_DIR, REPORTS_DIR, ASSETS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --- Dataset ---------------------------------------------------------------
# Wisconsin Diagnostic Breast Cancer dataset (UCI ML Repository, via scikit-learn).
# 569 instances, 30 numeric features derived from digitized fine-needle aspirate
# images of breast masses. Target: 0 = malignant, 1 = benign.
TARGET_COLUMN = "target"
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
N_SPLITS = 5
SCALER_NAME = "standard"
# Feature selection: keep the top-K features ranked by ANOVA F-value.
# Set to None to keep all features.
SELECT_K_BEST = 20

# --- Modelling ---------------------------------------------------------------
# Every model is a sklearn Pipeline: StandardScaler -> SelectKBest -> classifier,
# so cross-validation never leaks preprocessing statistics across folds.
MODEL_PARAMS = {
    "rf": {
        "name": "Random Forest",
        "search_space": {
            "clf__n_estimators": [150, 300],
            "clf__max_depth": [None, 8, 16],
            "clf__min_samples_split": [2, 5],
        },
        "base": {"random_state": RANDOM_STATE, "n_jobs": -1},
    },
    "xgb": {
        "name": "XGBoost",
        "search_space": {
            "clf__n_estimators": [150, 300],
            "clf__learning_rate": [0.03, 0.06],
            "clf__max_depth": [3, 5],
        },
        "base": {"random_state": RANDOM_STATE, "eval_metric": "logloss"},
    },
    "gb": {
        "name": "Gradient Boosting",
        "search_space": {
            "clf__n_estimators": [150, 300],
            "clf__learning_rate": [0.03, 0.06],
            "clf__max_depth": [2, 3, 4],
        },
        "base": {"random_state": RANDOM_STATE},
    },
    "lr": {
        "name": "Logistic Regression",
        "search_space": {"clf__C": [0.1, 1.0, 10.0],
                         "clf__max_iter": [1000]},
        "base": {"random_state": RANDOM_STATE},
    },
    "svc": {
        "name": "Support Vector Machine",
        "search_space": {"clf__C": [0.5, 1.0, 4.0],
                         "clf__kernel": ["rbf"],
                         "clf__gamma": ["scale"]},
        "base": {"random_state": RANDOM_STATE, "probability": True},
    },
    "mlp": {
        "name": "Neural Network (MLP)",
        "search_space": {"clf__hidden_layer_sizes": [(32,), (64, 32)],
                         "clf__alpha": [0.001, 0.01],
                         "clf__max_iter": [400],
                         "clf__early_stopping": [True]},
        "base": {"random_state": RANDOM_STATE},
    },
}
ENSEMBLE_MEMBERS = ["rf", "xgb", "gb"]  # baselines excluded from ensemble

# --- Ensemble ---------------------------------------------------------------
# Soft voting: weighted mean of member predict_proba outputs.
# Weights are derived from OUT-OF-FOLD AUC on the training folds only
# (never the test set). Set USE_PERFORMANCE_WEIGHTS=False for equal weights.
USE_PERFORMANCE_WEIGHTS = True

# --- Decision threshold ------------------------------------------------------
# Tuned on out-of-fold training predictions only (maximize F1 for the
# malignant class). Stored per-model in artifacts/thresholds.json.
THRESHOLD_METRIC = "f1"   # "f1" or "youden"

# --- Risk stratification ----------------------------------------------------
# CONFIGURABLE demo thresholds on P(malignant) — NOT clinically validated.
# Consistency rule (see src/risk_assessment.py): a benign prediction can never
# be "High Risk" and a malignant prediction can never be "Low Risk".
RISK_THRESHOLDS = {"low_max": 0.40, "medium_max": 0.70}
RISK_LABELS = {"low": "Low Risk", "medium": "Medium Risk", "high": "High Risk"}

# --- App ---------------------------------------------------------------------
APP_TITLE = ("Breast Cancer Predictive Analytics Using Ensemble Machine "
             "Learning and Explainable AI")
APP_TAGLINE = "Explainable AI Clinical Decision Support — Research Prototype"
DISCLAIMER = (
    "This application is an academic research prototype. The model CLASSIFIES "
    "EXISTING samples as malignant or benign based on cell-nucleus image "
    "measurements; it does NOT predict future cancer and is NOT clinically "
    "validated. It must not be used for medical diagnosis, treatment "
    "decisions, or patient management. Always consult a qualified healthcare "
    "professional."
)

# Healthcare-themed palette
COLORS = {
    "primary": "#0E7C7B",
    "secondary": "#E4572E",
    "accent": "#F3B562",
    "bg": "#F7FAFA",
    "text": "#173F3E",
    "danger": "#C13B3B",
    "success": "#2E7D5B",
}
