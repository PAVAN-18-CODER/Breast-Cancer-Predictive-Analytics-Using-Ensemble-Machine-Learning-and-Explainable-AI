"""Data collection, exploration and preprocessing pipeline."""
from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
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
    # Map numeric target to readable labels for storage; encode on load.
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


def fit_preprocessor(X: pd.DataFrame, y: pd.Series):
    """Fit feature selection (SelectKBest) and scaling. Returns dict bundle."""
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=X.columns, index=X.index
    )

    selector = None
    selected_cols = list(X.columns)
    if config.SELECT_K_BEST and config.SELECT_K_BEST < X.shape[1]:
        selector = SelectKBest(f_classif, k=config.SELECT_K_BEST)
        selector.fit(X_scaled, y)
        mask = selector.get_support()
        selected_cols = list(np.array(X.columns)[mask])
        X_sel = X_scaled.loc[:, selected_cols]
    else:
        X_sel = X_scaled

    bundle = {
        "scaler": scaler,
        "selector": selector,
        "feature_columns": list(X.columns),
        "selected_columns": selected_cols,
    }
    return bundle, X_sel


def transform_preprocessor(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Apply a fitted preprocessor bundle to new raw data."""
    Xs = pd.DataFrame(
        bundle["scaler"].transform(X[bundle["feature_columns"]]),
        columns=bundle["feature_columns"],
    )
    if bundle["selector"] is not None:
        Xs = Xs[bundle["selected_columns"]]
    return Xs


def run_preprocessing() -> dict:
    """Full preprocessing pipeline. Saves artifacts and returns a summary."""
    df = load_or_fetch_dataset()
    df, clean_report = clean_data(df)
    df = encode_target(df)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[config.TARGET_COLUMN]

    # Stratified split on RAW features first, then fit scaler/selector on the
    # training fold only — prevents data leakage into the test fold.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )

    bundle, _ = fit_preprocessor(X_train_raw, y_train)
    X_train = transform_preprocessor(bundle, X_train_raw)
    X_test = transform_preprocessor(bundle, X_test_raw)

    joblib.dump(bundle, config.PREPROCESSOR_PATH)
    joblib.dump({"train": (X_train, y_train), "test": (X_test, y_test)},
                config.TRAIN_TEST_SPLIT_PATH)
    config.FEATURE_NAMES_PATH.write_text(json.dumps({
        "all_features": feature_cols,
        "selected_features": bundle["selected_columns"],
        "target": config.TARGET_COLUMN,
        "dataset": config.DATASET_NAME,
        "source": config.DATASET_SOURCE,
        "limitations": config.DATASET_LIMITATIONS,
    }, indent=2))

    summary = {
        "cleaning": clean_report,
        "n_features_total": len(feature_cols),
        "n_features_selected": len(bundle["selected_columns"]),
        "selected_features": bundle["selected_columns"],
        "class_distribution": y.value_counts().to_dict(),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "malignant_index": int(np.where(np.sort(y.unique()) == 0)[0][0])
        if 0 in y.unique() else 0,
    }
    return summary


if __name__ == "__main__":
    s = run_preprocessing()
    import pprint
    pprint.pprint(s)
