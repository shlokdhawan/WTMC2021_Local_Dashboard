"""
Tests for helpers.py — model loading, CSV validation, and prediction logic.

Run with:  pytest tests/ -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helpers import load_bundle, predict, validate_csv

BUNDLE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "rf_model_bundle.joblib",
)


# ── Fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def bundle():
    """Load the model bundle once for the entire test module."""
    return load_bundle(BUNDLE_PATH)


@pytest.fixture
def features(bundle):
    return bundle["features"]


@pytest.fixture
def valid_df(features):
    """Small DataFrame with all 54 features and plausible positive values."""
    rng = np.random.default_rng(42)
    data = {f: rng.random(5) * 100 for f in features}
    return pd.DataFrame(data)


# ── TestLoadBundle ──────────────────────────────────────────


class TestLoadBundle:
    def test_required_keys(self, bundle):
        for key in ("model", "features", "classes"):
            assert key in bundle, f"Missing required key: {key}"

    def test_feature_count(self, bundle):
        assert len(bundle["features"]) == 54

    def test_class_count(self, bundle):
        assert len(bundle["classes"]) == 25

    def test_model_type(self, bundle):
        from sklearn.ensemble import RandomForestClassifier

        assert isinstance(bundle["model"], RandomForestClassifier)

    def test_optional_metrics(self, bundle):
        for key in ("test_accuracy", "test_macro_f1", "test_weighted_f1"):
            assert key in bundle, f"Expected optional key: {key}"
            assert 0 <= bundle[key] <= 1, f"{key} out of [0, 1] range"

    def test_invalid_path_raises(self):
        with pytest.raises(Exception):
            load_bundle("this_file_does_not_exist.joblib")


# ── TestValidateCsv ─────────────────────────────────────────


class TestValidateCsv:
    def test_valid_data_passes(self, valid_df, features):
        X, errors, warnings = validate_csv(valid_df, features)
        assert X is not None
        assert errors == []
        assert X.shape == (5, 54)

    def test_missing_columns(self, features):
        df = pd.DataFrame({"col_a": [1, 2], "col_b": [3, 4]})
        X, errors, _ = validate_csv(df, features)
        assert X is None
        assert any("Missing" in e for e in errors)

    def test_non_numeric_values(self, features):
        data = {f: [1.0, 2.0, 3.0] for f in features}
        data[features[0]] = ["abc", "def", "ghi"]
        df = pd.DataFrame(data)
        X, errors, _ = validate_csv(df, features)
        assert X is None
        assert any("non-numeric" in e.lower() for e in errors)

    def test_nan_values(self, features):
        data = {f: [1.0, 2.0, 3.0] for f in features}
        data[features[0]] = [1.0, np.nan, 3.0]
        df = pd.DataFrame(data)
        X, errors, _ = validate_csv(df, features)
        assert X is None
        assert any("missing" in e.lower() or "nan" in e.lower() for e in errors)

    def test_inf_values(self, features):
        data = {f: [1.0, 2.0, 3.0] for f in features}
        data[features[0]] = [1.0, np.inf, 3.0]
        df = pd.DataFrame(data)
        X, errors, _ = validate_csv(df, features)
        assert X is None
        assert any("infinite" in e.lower() for e in errors)

    def test_negative_inf(self, features):
        data = {f: [1.0, 2.0, 3.0] for f in features}
        data[features[0]] = [1.0, -np.inf, 3.0]
        df = pd.DataFrame(data)
        X, errors, _ = validate_csv(df, features)
        assert X is None
        assert any("infinite" in e.lower() for e in errors)

    def test_negative_values_warning(self, features):
        data = {f: [-1.0, -2.0, -3.0] for f in features}
        df = pd.DataFrame(data)
        X, errors, warnings = validate_csv(df, features)
        assert X is not None
        assert errors == []
        assert any("negative" in w.lower() for w in warnings)

    def test_extra_columns_ignored(self, valid_df, features):
        df = valid_df.copy()
        df["Label"] = "BENIGN"
        df["extra_col"] = 999
        X, errors, _ = validate_csv(df, features)
        assert X is not None
        assert "Label" not in X.columns
        assert "extra_col" not in X.columns

    def test_empty_dataframe(self, features):
        df = pd.DataFrame(columns=features)
        X, errors, _ = validate_csv(df, features)
        assert X is None
        assert any("no data" in e.lower() for e in errors)


# ── TestPredict ─────────────────────────────────────────────


class TestPredict:
    def test_prediction_count(self, bundle, valid_df):
        X, _, _ = validate_csv(valid_df, bundle["features"])
        labels, confidence = predict(bundle["model"], X, bundle["classes"])
        assert len(labels) == len(valid_df)

    def test_labels_are_known_classes(self, bundle, valid_df):
        X, _, _ = validate_csv(valid_df, bundle["features"])
        labels, _ = predict(bundle["model"], X, bundle["classes"])
        for label in labels:
            assert label in bundle["classes"]

    def test_confidence_range(self, bundle, valid_df):
        X, _, _ = validate_csv(valid_df, bundle["features"])
        _, confidence = predict(bundle["model"], X, bundle["classes"])
        assert confidence is not None, "RF should support predict_proba"
        assert len(confidence) == len(valid_df)
        assert all(0.0 <= c <= 1.0 for c in confidence)

    def test_single_row(self, bundle, features):
        rng = np.random.default_rng(99)
        data = {f: [rng.random() * 100] for f in features}
        df = pd.DataFrame(data)
        X, errors, _ = validate_csv(df, features)
        assert errors == []
        labels, confidence = predict(bundle["model"], X, bundle["classes"])
        assert len(labels) == 1
        assert labels[0] in bundle["classes"]
