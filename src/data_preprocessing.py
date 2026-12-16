"""Data collection, exploration and preprocessing pipeline."""
from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config


def load_or_fetch_dataset() -> pd.DataFrame:
    """Load the dataset CSV; if absent, fetch the Wisconsin Breast Cancer
    dataset from scikit-learn and persist it to data/dataset.csv."""
    if config.DATASET_PATH.exists():
        return pd.read_csv(config.DATASET_PATH)

    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df[config.TARGET_COLUMN] = data.target
    df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].map(
        {0: "malignant", 1: "benign"}
    )
    config.DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATASET_PATH, index=False)
    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Handle missing values and duplicates. Returns (clean_df, report)."""
    report = {"rows_initial": int(len(df))}
    n_missing = int(df.isna().sum().sum())
    df = df.dropna()
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    report.update(
        missing_values_removed=n_missing,
        duplicates_removed=n_dup,
        rows_final=int(len(df)),
    )
    # Keep original row index so train/test membership can be verified.
    return df.reset_index(drop=True), report


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Encode target labels: malignant -> 0, benign -> 1."""
    df = df.copy()
    mapping = {"malignant": 0, "benign": 1, 0: 0, 1: 1, "M": 0, "B": 1}
    df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].map(mapping)
    if df[config.TARGET_COLUMN].isna().any():
        raise ValueError("Unrecognised target labels present in dataset.")
    df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].astype(int)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != config.TARGET_COLUMN]


def make_preprocessor() -> Pipeline:
    """StandardScaler -> SelectKBest preprocessing pipeline (unfitted)."""
    k = config.SELECT_K_BEST or 30
    return Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k)),
    ])


def selected_feature_names(pre: Pipeline) -> list[str]:
    """Names of features kept by a fitted preprocessor pipeline."""
    support = pre.named_steps["select"].get_support()
    return [c for c, keep in zip(pre.feature_names_in_, support) if keep]


def transform_preprocessor(pre: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply a fitted preprocessor pipeline; returns scaled+selected DataFrame."""
    arr = pre.transform(X)
    return pd.DataFrame(arr, columns=selected_feature_names(pre),
                        index=X.index)


def run_preprocessing() -> dict:
    """Full preprocessing pipeline. Saves artifacts and returns a summary."""
    df = load_or_fetch_dataset()
    df, clean_report = clean_data(df)
    df = encode_target(df)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[config.TARGET_COLUMN]

    # Stratified split on RAW features. Original row indices are preserved so
    # train/test disjointness can be verified (no leakage).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )
    train_idx = X_train.index.to_numpy()
    test_idx = X_test.index.to_numpy()

    # Fit preprocessing on the TRAINING fold only.
    pre = make_preprocessor()
    pre.fit(X_train, y_train)

    joblib.dump(pre, config.PREPROCESSOR_PATH)
    joblib.dump(
        {
            "train": (X_train.reset_index(drop=True),
                      y_train.reset_index(drop=True)),
            "test": (X_test.reset_index(drop=True),
                     y_test.reset_index(drop=True)),
            "train_indices": train_idx,
            "test_indices": test_idx,
        },
        config.SPLIT_PATH,
    )
    config.FEATURE_NAMES_PATH.write_text(json.dumps({
        "all_features": feature_cols,
        "selected_features": selected_feature_names(pre),
        "target": config.TARGET_COLUMN,
        "dataset": config.DATASET_NAME,
        "source": config.DATASET_SOURCE,
        "limitations": config.DATASET_LIMITATIONS,
    }, indent=2))

    summary = {
        "cleaning": clean_report,
        "n_features_total": len(feature_cols),
        "n_features_selected": len(selected_feature_names(pre)),
        "selected_features": selected_feature_names(pre),
        "class_distribution": y.value_counts().to_dict(),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_indices_head": train_idx[:5].tolist(),
        "test_indices_head": test_idx[:5].tolist(),
    }
    return summary


if __name__ == "__main__":
    s = run_preprocessing()
    import pprint
    pprint.pprint(s)
