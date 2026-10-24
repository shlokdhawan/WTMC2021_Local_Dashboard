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

from helpers import load_bundle, predict, validate_csv, validate_ea_ids_input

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


# ── TestValidateEaIdsInput ──────────────────────────────────


class TestValidateEaIdsInput:
    def test_empty_dataframe_returns_error(self):
        empty_df = pd.DataFrame()
        feat_df, meta_df, errors, warnings = validate_ea_ids_input(empty_df)
        assert feat_df is None
        assert meta_df is None
        assert any("no data" in e.lower() or "empty" in e.lower() for e in errors)

    def test_missing_features_returns_error(self):
        incomplete_df = pd.DataFrame({"src_port": [80], "dst_port": [443]})
        feat_df, meta_df, errors, warnings = validate_ea_ids_input(incomplete_df)
        assert feat_df is None
        assert meta_df is None
        assert any("missing" in e.lower() for e in errors)

    def test_valid_cicflowmeter_input_adapts_to_79_features(self):
        from ea_ids_feature_adapter import EA_IDS_TO_CIC_MAPPING, load_canonical_feature_names
        canonical = load_canonical_feature_names()
        # Build a valid row using snake_case
        data = {cic_col: [1.0] for cic_col in EA_IDS_TO_CIC_MAPPING.values()}
        data["src_ip"] = ["192.168.1.1"]
        data["dst_ip"] = ["10.0.0.1"]
        data["timestamp"] = ["2021-01-01 12:00:00"]
        df = pd.DataFrame(data)

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df)
        assert errors == []
        assert feat_df is not None
        assert len(feat_df.columns) == 79
        assert list(feat_df.columns) == canonical
        assert meta_df is not None
        assert "src_ip" in meta_df.columns
        assert meta_df["src_ip"].iloc[0] == "192.168.1.1"

    def test_nan_values_produce_non_blocking_warning(self):
        from ea_ids_feature_adapter import EA_IDS_TO_CIC_MAPPING
        data = {cic_col: [np.nan] for cic_col in EA_IDS_TO_CIC_MAPPING.values()}
        df = pd.DataFrame(data)

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df)
        assert errors == []
        assert feat_df is not None
        assert len(feat_df) == 1
        assert any("imputed" in w.lower() for w in warnings)

    def test_legacy_54_feature_rejected_with_clear_explanation(self, features):
        """A 54-feature legacy file must not be silently accepted and must explain missing features."""
        data = {f: [1.0] for f in features}
        df = pd.DataFrame(data)
        assert len(df.columns) == 54

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df)
        assert feat_df is None
        assert len(errors) > 0
        err_msg = errors[0].lower()
        assert "54" in err_msg or "legacy" in err_msg
        assert "missing" in err_msg
        assert "79" in err_msg or "canonical" in err_msg

    def test_extra_columns_produce_notice(self):
        """Extra columns should not cause failure but produce a descriptive notice."""
        from ea_ids_feature_adapter import load_canonical_feature_names
        canonical = load_canonical_feature_names()
        data = {col: [1.0] for col in canonical}
        data["extra_column_1"] = ["extra_value"]
        data["Label"] = ["BENIGN"]
        df = pd.DataFrame(data)

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df)
        assert errors == []
        assert feat_df is not None
        assert len(feat_df.columns) == 79
        assert any("extra column" in w.lower() for w in warnings)

    def test_non_numeric_values_produce_notice(self):
        """Non-numeric values in feature columns should be coerced and flagged for median imputation."""
        from ea_ids_feature_adapter import load_canonical_feature_names
        canonical = load_canonical_feature_names()
        data = {col: [1.0] for col in canonical}
        data[canonical[0]] = ["non_numeric_string"]
        df = pd.DataFrame(data)

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df)
        assert errors == []
        assert feat_df is not None
        assert len(feat_df) == 1
        assert any("non-numeric" in w.lower() for w in warnings)

    def test_canonical_title_case_input_accepted(self):
        """Direct 79-feature Title Case input should be accepted in canonical order."""
        from ea_ids_feature_adapter import load_canonical_feature_names
        canonical = load_canonical_feature_names()
        data = {col: [42.0] for col in canonical}
        df = pd.DataFrame(data)

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df)
        assert errors == []
        assert feat_df is not None
        assert list(feat_df.columns) == canonical
        assert feat_df.shape == (1, 79)


# ── TestPerClassEvaluationArtifacts ─────────────────────────


class TestPerClassEvaluationArtifacts:
    def test_per_class_comparison_csv_exists_and_valid(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(project_root, "captures", "evaluation", "ea_ids_per_class_comparison.csv")
        assert os.path.exists(csv_path), "ea_ids_per_class_comparison.csv must exist"

        df = pd.read_csv(csv_path)
        assert len(df) == 25, f"Expected 25 classes, found {len(df)}"
        assert "class" in df.columns
        assert "support" in df.columns

        expected_models = [
            "Decision Tree",
            "Random Forest",
            "DT + RF Cascade (T=3)",
            "Original DNN",
            "Class-Weighted DNN",
        ]
        for m in expected_models:
            assert f"{m}_precision" in df.columns
            assert f"{m}_recall" in df.columns
            assert f"{m}_f1" in df.columns

    def test_confusion_matrices_json_exists_and_valid(self):
        import json
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        json_path = os.path.join(project_root, "captures", "evaluation", "ea_ids_confusion_matrices.json")
        assert os.path.exists(json_path), "ea_ids_confusion_matrices.json must exist"

        with open(json_path, "r") as f:
            cms = json.load(f)

        expected_models = [
            "Decision Tree",
            "Random Forest",
            "DT + RF Cascade (T=3)",
            "Original DNN",
            "Class-Weighted DNN",
        ]
        for m in expected_models:
            assert m in cms, f"Missing confusion matrix for {m}"
            matrix = np.array(cms[m])
            assert matrix.shape == (25, 25), f"Expected 25x25 matrix for {m}, got {matrix.shape}"

