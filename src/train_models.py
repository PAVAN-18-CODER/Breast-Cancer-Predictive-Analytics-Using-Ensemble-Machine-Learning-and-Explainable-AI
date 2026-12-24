"""Model training with leakage-free CV, tuning, thresholds and calibration.

Design
------
* Every model is a sklearn ``Pipeline``:
  ``StandardScaler -> SelectKBest -> classifier`` operating on RAW features.
  Because preprocessing lives inside the pipeline, each CV fold refits the
  scaler and selector on that fold's training data only — no leakage.
* Hyperparameters are tuned with ``RandomizedSearchCV`` on the TRAINING set
  only. The held-out TEST set is touched exactly once, after all selection.
* The decision threshold is tuned on out-of-fold (OOF) probabilities produced
  by 5-fold stratified CV on the training set — never on test data.
* Ensemble weights (if enabled) are derived from OOF AUC on the training
  folds — never from test performance.
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    GradientBoostingClassifier, RandomForestClassifier, VotingClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import config

warnings.filterwarnings("ignore", category=UserWarning)

MODEL_PATHS = {
    "rf": config.RF_MODEL_PATH,
    "xgb": config.XGB_MODEL_PATH,
    "gb": config.GB_MODEL_PATH,
    "lr": config.LR_MODEL_PATH,
    "svc": config.SVC_MODEL_PATH,
    "mlp": config.MLP_MODEL_PATH,
}

CLASSIFIERS = {
    "rf": RandomForestClassifier,
    "xgb": XGBClassifier,
    "gb": GradientBoostingClassifier,
    "lr": LogisticRegression,
    "svc": SVC,
    "mlp": MLPClassifier,
}


def make_pipeline(model_key: str, params: dict | None = None) -> Pipeline:
    """Build scaler -> selector -> classifier pipeline for raw features."""
    spec = config.MODEL_PARAMS[model_key]
    clf = CLASSIFIERS[model_key](**{**spec["base"], **(params or {})})
    return Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif, k=config.SELECT_K_BEST or 30)),
        ("clf", clf),
    ])


def malignant_proba_index(model_or_pipe) -> int:
    """Column index of the malignant class (label 0) in predict_proba output."""
    clf = model_or_pipe
    if isinstance(clf, Pipeline):
        clf = clf.named_steps["clf"]
    classes = list(clf.classes_)
    return classes.index(0) if 0 in classes else 1


def malignant_proba(model_or_pipe, X) -> np.ndarray:
    proba = model_or_pipe.predict_proba(X)
    return proba[:, malignant_proba_index(model_or_pipe)]


# ---------------------------------------------------------------------------
# Cross-validation helpers (all on training data only)
# ---------------------------------------------------------------------------

def _fold_metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    # labels are 0/1 where 0=malignant; treat malignant as positive class
    y_bin = (np.asarray(y_true) == 0).astype(int)
    p_bin = (prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_bin, p_bin)),
        "precision": float(precision_score(y_bin, p_bin, zero_division=0)),
        "recall": float(recall_score(y_bin, p_bin, zero_division=0)),
        "f1": float(f1_score(y_bin, p_bin, zero_division=0)),
        "auc": float(roc_auc_score(y_bin, prob)),
    }


def tune_threshold(oof_prob: np.ndarray, y_train,
                   metric: str = "f1") -> float:
    """Pick decision threshold on OOF probabilities (train folds only)."""
    y_bin = (np.asarray(y_train) == 0).astype(int)
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        p = (oof_prob >= t).astype(int)
        if metric == "youden":
            tp = ((p == 1) & (y_bin == 1)).sum()
            tn = ((p == 0) & (y_bin == 0)).sum()
            fp = ((p == 1) & (y_bin == 0)).sum()
            fn = ((p == 0) & (y_bin == 1)).sum()
            score = (tp / max(tp + fn, 1)) - (fp / max(fp + tn, 1))
        else:
            score = f1_score(y_bin, p, zero_division=0)
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t


def cv_oof(pipe: Pipeline, X_train, y_train, n_splits: int = 5):
    """Stratified k-fold CV producing out-of-fold malignant probabilities.

    Returns (oof_prob, fold_metrics_list). Each fold's pipeline is a fresh
    clone fitted on that fold's training portion only.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=config.RANDOM_STATE)
    oof = np.zeros(len(y_train))
    fold_metrics = []
    for tr_idx, va_idx in skf.split(X_train, y_train):
        fold_pipe = clone(pipe)
        fold_pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        prob = malignant_proba(fold_pipe, X_train.iloc[va_idx])
        oof[va_idx] = prob
        fold_metrics.append(_fold_metrics(y_train.iloc[va_idx], prob, 0.5))
    return oof, fold_metrics


def summarize_folds(fold_metrics: list[dict]) -> dict:
    """Mean and std across CV folds for each metric."""
    out = {}
    for key in ("accuracy", "precision", "recall", "f1", "auc"):
        vals = np.array([f[key] for f in fold_metrics])
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out


# ---------------------------------------------------------------------------
# Hyperparameter tuning (training set only)
# ---------------------------------------------------------------------------

def tune_model(model_key: str, X_train, y_train,
               n_iter: int = 8) -> tuple[Pipeline, dict]:
    """RandomizedSearchCV over the classifier params, 3-fold inner CV."""
    spec = config.MODEL_PARAMS[model_key]
    base_pipe = make_pipeline(model_key)
    search = RandomizedSearchCV(
        base_pipe,
        spec["search_space"],
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=3, shuffle=True,
                           random_state=config.RANDOM_STATE),
        scoring="roc_auc",
        random_state=config.RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_params = {
        k.replace("clf__", ""): v for k, v in search.best_params_.items()
    }
    return search.best_estimator_, best_params


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_probabilities(y_true, prob: np.ndarray,
                           threshold: float = 0.5) -> dict:
    """Full metric suite from malignant probabilities."""
    y_bin = (np.asarray(y_true) == 0).astype(int)
    pred_bin = (prob >= threshold).astype(int)
    pred_labels = np.where(pred_bin == 1, 0, 1)  # malignant->0, benign->1
    fpr, tpr, _ = roc_curve(y_bin, prob)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_bin, pred_bin)),
        "precision_malignant": float(
            precision_score(y_bin, pred_bin, zero_division=0)),
        "recall_malignant": float(
            recall_score(y_bin, pred_bin, zero_division=0)),
        "f1_malignant": float(f1_score(y_bin, pred_bin, zero_division=0)),
        "auc": float(roc_auc_score(y_bin, prob)),
        "brier_score": float(brier_score_loss(y_bin, prob)),
        # y_bin/pred_bin use 1=malignant, 0=benign. labels=[1, 0] forces
        # malignant-first row/column order so stored matrices match the
        # "Malignant, Benign" axis labels used by confusion_matrix_figure.
        "confusion_matrix": confusion_matrix(
            y_bin, pred_bin, labels=[1, 0]).tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "predicted_labels": pred_labels.tolist(),
    }


def calibration_data(y_true, prob: np.ndarray, n_bins: int = 10):
    """Calibration curve + Brier score for reliability diagrams."""
    y_bin = (np.asarray(y_true) == 0).astype(int)
    frac_pos, mean_pred = calibration_curve(y_bin, prob, n_bins=n_bins,
                                            strategy="uniform")
    return {
        "fraction_positive": frac_pos.tolist(),
        "mean_predicted": mean_pred.tolist(),
        "brier_score": float(brier_score_loss(y_bin, prob)),
    }


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def load_split():
    return joblib.load(config.SPLIT_PATH)


def train_all(save: bool = True, n_iter: int = 8) -> dict:
    """Full training pipeline. Returns metrics dict (also persisted)."""
    split = load_split()
    X_train, y_train = split["train"]
    X_test, y_test = split["test"]

    results = {}
    oof_probs = {}
    test_probs = {}
    trained_pipes = {}

    for key in config.MODEL_PARAMS:
        print(f"[train] tuning {key} ...", flush=True)
        pipe, best_params = tune_model(key, X_train, y_train, n_iter=n_iter)
        print(f"[train] {key} best params: {best_params}", flush=True)

        print(f"[train] {key} 5-fold CV ...", flush=True)
        oof, fold_metrics = cv_oof(pipe, X_train, y_train,
                                   n_splits=config.N_SPLITS)
        threshold = tune_threshold(oof, y_train, config.THRESHOLD_METRIC)

        # Final fit on the whole training set -> single test evaluation.
        final_pipe = clone(pipe)
        final_pipe.fit(X_train, y_train)
        tprob = malignant_proba(final_pipe, X_test)

        results[key] = {
            "name": config.MODEL_PARAMS[key]["name"],
            "best_params": best_params,
            "cv": summarize_folds(fold_metrics),
            "oof_metrics": evaluate_probabilities(y_train, oof, threshold),
            "test": evaluate_probabilities(y_test, tprob, threshold),
            "calibration": calibration_data(y_test, tprob),
        }
        oof_probs[key] = oof
        test_probs[key] = tprob
        trained_pipes[key] = final_pipe
        if save:
            joblib.dump(final_pipe, MODEL_PATHS[key])
        print(f"[train] {key} test acc={results[key]['test']['accuracy']:.4f} "
              f"auc={results[key]['test']['auc']:.4f} "
              f"thr={threshold:.3f}", flush=True)

    # ---------------- Ensemble (ensemble members only) ---------------------
    members = config.ENSEMBLE_MEMBERS

    if config.USE_PERFORMANCE_WEIGHTS:
        # Weight by OOF AUC on TRAINING folds only — never test performance.
        aucs = np.array([
            roc_auc_score((np.asarray(y_train) == 0).astype(int),
                          oof_probs[m]) for m in members
        ])
        weights = aucs / aucs.sum()
    else:
        weights = np.ones(len(members)) / len(members)
    member_oof_w = np.average(
        np.vstack([oof_probs[m] for m in members]), axis=0, weights=weights)

    ens_threshold = tune_threshold(member_oof_w, y_train,
                                   config.THRESHOLD_METRIC)

    # NOTE: VotingClassifier refits clones of the member pipelines on the full
    # training set. All members are deterministic given RANDOM_STATE, so its
    # probabilities match the weighted average used for OOF/threshold tuning.
    ensemble = VotingClassifier(
        estimators=[(m, trained_pipes[m]) for m in members],
        voting="soft", weights=list(weights), n_jobs=-1,
    )
    ensemble.fit(X_train, y_train)
    ens_test_prob = malignant_proba(ensemble, X_test)

    results["ensemble"] = {
        "name": "Soft-Voting Ensemble",
        "members": members,
        "weights": {m: float(w) for m, w in zip(members, weights)},
        "weight_source": "out-of-fold train AUC" if
            config.USE_PERFORMANCE_WEIGHTS else "uniform",
        "cv": _ensemble_cv_summary(member_oof_w, y_train),
        "oof_metrics": evaluate_probabilities(y_train, member_oof_w,
                                              ens_threshold),
        "test": evaluate_probabilities(y_test, ens_test_prob, ens_threshold),
        "calibration": calibration_data(y_test, ens_test_prob),
        "threshold": ens_threshold,
    }

    metrics_doc = {
        "dataset": config.DATASET_NAME,
        "test_size": int(len(X_test)),
        "train_size": int(len(X_train)),
        "n_splits": config.N_SPLITS,
        "threshold_metric": config.THRESHOLD_METRIC,
        "models": {k: v for k, v in results.items()},
        "note": ("CV metrics are mean±std over stratified folds with the "
                 "preprocessing Pipeline inside each fold (no leakage). "
                 "Hyperparameters and decision thresholds were selected on "
                 "training folds only; the test set was evaluated once."),
    }

    if save:
        joblib.dump(ensemble, config.ENSEMBLE_MODEL_PATH)
        config.METRICS_PATH.write_text(json.dumps(metrics_doc, indent=2))
        config.THRESHOLDS_PATH.write_text(json.dumps(
            {k: {"threshold": v["test"]["threshold"],
                 "oof_threshold": v["oof_metrics"]["threshold"]}
             for k, v in results.items()}, indent=2))
        config.ENSEMBLE_INFO_PATH.write_text(json.dumps({
            "members": members,
            "weights": results["ensemble"]["weights"],
            "weight_source": results["ensemble"]["weight_source"],
            "threshold": ens_threshold,
        }, indent=2))
    return metrics_doc


def _ensemble_cv_summary(member_oof_w, y_train):
    """Per-fold metrics for the weighted ensemble from pooled OOF probabilities.

    Each fold's validation slice of the pooled OOF predictions is scored, giving
    an honest estimate of fold-to-fold spread without refitting members.
    """
    skf = StratifiedKFold(n_splits=config.N_SPLITS, shuffle=True,
                          random_state=config.RANDOM_STATE)
    fold_metrics = []
    y_arr = np.asarray(y_train)
    for _, va_idx in skf.split(np.zeros(len(y_arr)), y_arr):
        fold_metrics.append(
            _fold_metrics(y_arr[va_idx], member_oof_w[va_idx], 0.5))
    return summarize_folds(fold_metrics)


if __name__ == "__main__":
    doc = train_all()
    for k, v in doc["models"].items():
        t = v["test"]
        cv = v.get("cv", {})
        acc = cv.get("accuracy", {}).get("mean", t["accuracy"])
        print(f"{k:8s} cv_acc={acc:.4f} test_acc={t['accuracy']:.4f} "
              f"test_auc={t['auc']:.4f} brier={t['brier_score']:.4f}")
