"""Tests for preprocessing, models, ensemble, risk and reports."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

import config
from src import data_preprocessing as dp
from src import ensemble as ens
from src import explainability as xa
from src import report_generation as rg
from src import risk_assessment as ra
from src.train_models import malignant_proba


@pytest.fixture(scope="module")
def pre():
    return joblib.load(config.PREPROCESSOR_PATH)


@pytest.fixture(scope="module")
def split():
    return joblib.load(config.SPLIT_PATH)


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

    def test_transform_shape(self, pre, split):
        X_train, _ = split["train"]
        Xp = dp.transform_preprocessor(pre, X_train.head(5))
        assert Xp.shape[1] == len(dp.selected_feature_names(pre))
        assert Xp.shape[1] == config.SELECT_K_BEST

    def test_no_leakage_split(self, split):
        """Train and test row indices must be disjoint (no leakage)."""
        tr = set(split["train_indices"].tolist())
        te = set(split["test_indices"].tolist())
        assert tr.isdisjoint(te), "train/test index overlap detected"
        assert len(tr) == 455 and len(te) == 114
        X_train, X_test = split["train"][0], split["test"][0]
        assert list(X_train.columns) == list(X_test.columns)
        # raw (unscaled) values are stored — sanity check magnitudes
        assert X_train["mean radius"].mean() > 10


class TestModels:
    def test_all_models_load_and_predict(self, split):
        X_test, _ = split["test"]
        X_test = X_test.head(10)
        for key in config.MODEL_PARAMS:
            model = ens.load_model(key)
            prob = model.predict_proba(X_test)
            assert prob.shape == (10, 2)
            assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-6)

    def test_ensemble_loads(self):
        model = ens.load_model("ensemble")
        assert hasattr(model, "predict_proba")

    def test_pipeline_takes_raw_features(self, split):
        """Model pipelines must accept the 30 raw features directly."""
        X_test, _ = split["test"]
        model = ens.load_model("rf")
        assert model.predict_proba(X_test.head(3)).shape == (3, 2)

    def test_missing_model_raises_helpful_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "RF_MODEL_PATH", tmp_path / "nope.pkl")
        with pytest.raises(FileNotFoundError, match="train.py"):
            ens.load_model("rf")

    def test_metrics_file(self):
        m = json.loads(config.METRICS_PATH.read_text())
        for key in list(config.MODEL_PARAMS) + ["ensemble"]:
            assert key in m["models"]
        ens_m = m["models"]["ensemble"]
        assert 0.8 < ens_m["test"]["accuracy"] <= 1.0
        assert 0.8 < ens_m["test"]["auc"] <= 1.0
        # CV mean±std present for every model
        for key, v in m["models"].items():
            assert "mean" in v["cv"]["accuracy"]
            assert "std" in v["cv"]["accuracy"]

    def test_ensemble_confusion_matrix_malignant_first(self):
        """Stored CM must be malignant-first: row 0 = actual malignant,
        col 0 = predicted malignant -> [[TP, FN], [FP, TN]]."""
        m = json.loads(config.METRICS_PATH.read_text())
        cm = m["models"]["ensemble"]["test"]["confusion_matrix"]
        assert cm == [[39, 3], [3, 69]]
        # sanity: row/col sums match class counts (42 malignant, 72 benign)
        assert sum(cm[0]) == 42 and sum(cm[1]) == 72
        assert cm[0][0] + cm[1][0] == 42 and cm[0][1] + cm[1][1] == 72

    def test_ensemble_weights_from_train_oof(self):
        info = json.loads(config.ENSEMBLE_INFO_PATH.read_text())
        assert info["weight_source"] == "out-of-fold train AUC"
        assert set(info["weights"]) == set(config.ENSEMBLE_MEMBERS)
        assert abs(sum(info["weights"].values()) - 1.0) < 1e-6

    def test_thresholds_file(self):
        th = json.loads(config.THRESHOLDS_PATH.read_text())
        for key in list(config.MODEL_PARAMS) + ["ensemble"]:
            assert 0.0 < th[key]["oof_threshold"] < 1.0


class TestRisk:
    def test_risk_categories(self):
        assert ra.risk_category(0.1, predicted_class=1) == "low"
        assert ra.risk_category(0.5, predicted_class=1) == "medium"
        assert ra.risk_category(0.9, predicted_class=0) == "high"

    def test_risk_class_consistency(self):
        # malignant prediction can never be "low"
        assert ra.risk_category(0.1, predicted_class=0) == "medium"
        # benign prediction can never be "high"
        assert ra.risk_category(0.9, predicted_class=1) == "medium"

    def test_assess_output(self, split):
        X_test, _ = split["test"]
        model = ens.load_model("ensemble")
        prob = float(malignant_proba(model, X_test.iloc[[0]])[0])
        pred = 0 if prob >= ens.ensemble_threshold() else 1
        out = ra.assess(prob, pred)
        assert out["predicted_class"] in (0, 1)
        assert 0.0 <= out["malignant_probability"] <= 1.0
        assert out["risk_category"] in ("low", "medium", "high")


class TestExplainability:
    def test_shap_contributions_raw_input(self, split):
        X_test, _ = split["test"]
        contrib = xa.shap_feature_contributions(X_test.iloc[[0]], top_n=5)
        assert len(contrib) == 5
        assert {"feature", "shap_value", "raw_value",
                "scaled_value"} <= set(contrib.columns)
        assert contrib["abs_shap"].is_monotonic_decreasing

    def test_shap_scope_label_present(self):
        assert "Random Forest" in xa.SHAP_SCOPE_LABEL

    def test_shap_global_png(self):
        png = xa.shap_global_summary_png(max_samples=40)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"

    def test_lime_explanation(self, split):
        X_test, _ = split["test"]
        exp = xa.lime_explain_row(X_test.iloc[[0]], num_features=5,
                                  num_samples=1000)
        table = xa.lime_feature_table(exp, class_id=0)
        assert not table.empty
        assert "feature" in table.columns and "weight" in table.columns
        assert len(xa.lime_html(exp)) > 100

    def test_feature_value_table(self, split):
        X_test, _ = split["test"]
        tbl = xa.feature_value_table(X_test.iloc[[0]])
        assert len(tbl) == 30
        assert {"raw_value", "scaled_value"} <= set(tbl.columns)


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
                "decision_threshold": 0.5,
            },
            contributions=[{"feature": "worst area", "shap_value": 0.5}],
            explanation_text="Test explanation.",
        )
        assert pdf[:5] == b"%PDF-"
        assert len(pdf) > 1000
