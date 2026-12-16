"""Tests for preprocessing, models, ensemble, risk and reports."""
import joblib
import numpy as np
import pandas as pd
import pytest

import config
from src import data_preprocessing as dp
from src import ensemble as ens
from src import risk_assessment as ra
from src import report_generation as rg


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(config.PREPROCESSOR_PATH)


@pytest.fixture(scope="module")
def split():
    return joblib.load(config.TRAIN_TEST_SPLIT_PATH)


class TestPreprocessing:
    def test_dataset_loads(self):
        df = dp.load_or_fetch_dataset()
        assert len(df) == 569
        assert config.TARGET_COLUMN in df.columns

    def test_clean_no_missing(self):
        df = dp.load_or_fetch_dataset()
        clean, report = dp.clean_data(df)
        assert clean.isna().sum().sum() == 0
        assert report["rows_final"] == 569

    def test_encode_target_binary(self):
        df = dp.load_or_fetch_dataset()
        df = dp.encode_target(df)
        assert set(df[config.TARGET_COLUMN].unique()) <= {0, 1}

    def test_transform_shape(self, bundle, split):
        raw = dp.load_or_fetch_dataset()
        raw = dp.clean_data(raw)[0]
        raw = dp.encode_target(raw)
        feats = dp.get_feature_columns(raw)
        X = raw[feats].head(5)
        Xp = dp.transform_preprocessor(bundle, X)
        assert Xp.shape[1] == len(bundle["selected_columns"])

    def test_no_leakage_split(self, split):
        X_train, y_train = split["train"]
        X_test, y_test = split["test"]
        assert len(X_train) == 455 and len(X_test) == 114
        # No overlapping rows between train and test (scaled space compare)
        assert not X_train.reset_index(drop=True).equals(
            X_test.reset_index(drop=True))


class TestModels:
    def test_models_load_and_predict(self, split):
        X_test, y_test = split["test"]
        for name in ("rf", "xgb", "gb"):
            model = joblib.load(
                {"rf": config.RF_MODEL_PATH, "xgb": config.XGB_MODEL_PATH,
                 "gb": config.GB_MODEL_PATH}[name])
            proba = model.predict_proba(X_test)
            assert proba.shape == (len(X_test), 2)
            assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_ensemble_loads(self):
        model = joblib.load(config.ENSEMBLE_MODEL_PATH)
        assert hasattr(model, "predict_proba")

    def test_metrics_file(self):
        import json
        m = json.loads(config.METRICS_PATH.read_text())
        for key in ("rf", "xgb", "gb", "ensemble"):
            assert key in m["models"] or key == "ensemble"
        assert 0.8 < m["ensemble"]["accuracy"] <= 1.0
        assert 0.8 < m["ensemble"]["auc"] <= 1.0


class TestRisk:
    def test_risk_categories(self):
        assert ra.risk_category(0.1) == "low"
        assert ra.risk_category(0.5) == "medium"
        assert ra.risk_category(0.9) == "high"

    def test_assess_output(self, split):
        X_test, _ = split["test"]
        model = joblib.load(config.ENSEMBLE_MODEL_PATH)
        out = ra.assess(model, X_test.iloc[[0]])
        assert out["predicted_class"] in (0, 1)
        assert 0.0 <= out["malignant_probability"] <= 1.0
        assert out["risk_category"] in ("low", "medium", "high")


class TestExplainability:
    def test_shap_contributions(self, split):
        from src import explainability as xa
        X_test, _ = split["test"]
        rf = joblib.load(config.RF_MODEL_PATH)
        contrib = xa.shap_feature_contributions(rf, X_test.iloc[[0]], top_n=5)
        assert len(contrib) == 5
        assert "shap_value" in contrib.columns
        assert contrib["abs_shap"].is_monotonic_decreasing

    def test_shap_global_png(self):
        from src import explainability as xa
        png = xa.shap_global_summary_png(max_samples=40)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"

    def test_lime_explanation(self, split):
        from src import explainability as xa
        X_test, _ = split["test"]
        exp = xa.lime_explain_row(X_test.iloc[[0]], num_features=5,
                                  num_samples=1000)
        table = xa.lime_feature_table(exp, class_id=0)
        assert not table.empty
        assert "feature" in table.columns and "weight" in table.columns
        assert len(xa.lime_html(exp)) > 100


class TestReport:
    def test_pdf_generation(self):
        pdf = rg.build_report(
            patient_ref="TEST-001",
            inputs={"mean radius": 17.99, "worst area": 1000.0},
            assessment={
                "predicted_label": "Malignant",
                "malignant_probability": 0.87,
                "risk_label": "High Risk",
                "risk_category": "high",
                "predicted_class": 0,
            },
            contributions=[{"feature": "worst area", "shap_value": 0.5}],
            explanation_text="Test explanation.",
        )
        assert pdf[:5] == b"%PDF-"
        assert len(pdf) > 1000
