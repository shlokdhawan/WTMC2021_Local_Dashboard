"""
Focused Verification Tests for Step 3 of EA-IDS Migration.
==========================================================
Verifies:
1. All five model modes load and predict.
2. CSV prediction handles correct, missing, extra, nonnumeric, and 54-feature legacy columns.
3. Per-class metrics and confusion matrices come from EA-IDS evaluation artifacts.
4. Overview and active prediction pages show consistent 79-feature / 25-class schemas.
5. Existing PCAP replay remains functional.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ea_ids_pipeline import EAIDSPipeline, resolve_rf_model_path
from ea_ids_feature_adapter import (
    load_canonical_feature_names,
    adapt_cicflowmeter_to_ea_ids,
)
from helpers import validate_ea_ids_input
from replay_pcap_ea_ids import run_pcap_replay


@pytest.fixture(scope="module")
def canonical_features():
    return load_canonical_feature_names()


@pytest.fixture(scope="module")
def label_classes():
    import joblib
    le = joblib.load(PROJECT_ROOT / "models" / "ea_ids" / "ea_ids_label_encoder.joblib")
    return list(le.classes_)


@pytest.fixture(scope="module")
def sample_79_df(canonical_features):
    rng = np.random.default_rng(42)
    data = {f: rng.uniform(0, 50, 10) for f in canonical_features}
    return pd.DataFrame(data)


# ── Test 1: All Five Model Modes Load and Predict ────────────────────────────


class TestFiveModesInference:
    @pytest.mark.parametrize("mode", ["tree", "cascade", "rf", "dnn", "dnn_weighted"])
    def test_mode_predicts_successfully(self, mode, sample_79_df, label_classes):
        pipeline = EAIDSPipeline(project_root=PROJECT_ROOT, mode=mode, leaf_support_threshold=3)
        preds = pipeline.predict(sample_79_df)

        assert isinstance(preds, pd.DataFrame)
        assert len(preds) == len(sample_79_df)
        assert "predicted_label" in preds.columns
        for lbl in preds["predicted_label"]:
            assert lbl in label_classes

        # Verify mode-specific columns
        if mode in {"tree", "cascade"}:
            assert "initial_tree_label" in preds.columns
            assert "leaf_support" in preds.columns
            assert (preds["leaf_support"] >= 0).all()

        if mode == "cascade":
            assert "routed_to_random_forest" in preds.columns

        assert "per_flow_latency_ms" in preds.columns
        assert (preds["per_flow_latency_ms"] >= 0).all()


# ── Test 2: CSV Prediction Input Handling ────────────────────────────────────


class TestCsvInputHandling:
    def test_correct_79_canonical_input(self, sample_79_df, canonical_features):
        feat_df, meta_df, errors, warnings = validate_ea_ids_input(sample_79_df)
        assert errors == []
        assert feat_df is not None
        assert list(feat_df.columns) == canonical_features

    def test_missing_columns_rejected_with_clear_error(self, sample_79_df):
        incomplete_df = sample_79_df.drop(columns=[sample_79_df.columns[0], sample_79_df.columns[1]])
        feat_df, meta_df, errors, warnings = validate_ea_ids_input(incomplete_df)
        assert feat_df is None
        assert len(errors) > 0
        assert "missing" in errors[0].lower()

    def test_legacy_54_feature_rejected_with_explanation(self):
        import joblib
        bundle_path = PROJECT_ROOT / "rf_model_bundle.joblib"
        if bundle_path.exists():
            bundle = joblib.load(bundle_path)
            legacy_cols = bundle["features"]
            df_54 = pd.DataFrame({col: [1.0] * 5 for col in legacy_cols})
            assert len(df_54.columns) == 54

            feat_df, meta_df, errors, warnings = validate_ea_ids_input(df_54)
            assert feat_df is None
            assert len(errors) > 0
            err_text = errors[0].lower()
            assert "54" in err_text or "legacy" in err_text
            assert "missing" in err_text

    def test_extra_columns_handled_and_reported(self, sample_79_df, canonical_features):
        df_with_extra = sample_79_df.copy()
        df_with_extra["Extra_Col_A"] = "test_meta"
        df_with_extra["Extra_Col_B"] = 999.9

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df_with_extra)
        assert errors == []
        assert feat_df is not None
        assert list(feat_df.columns) == canonical_features
        assert any("extra column" in w.lower() for w in warnings)

    def test_nonnumeric_values_handled_and_reported(self, sample_79_df):
        df_with_nonnum = sample_79_df.copy()
        df_with_nonnum.iloc[0, 0] = "corrupt_string_value"

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(df_with_nonnum)
        assert errors == []
        assert feat_df is not None
        assert np.isnan(feat_df.iloc[0, 0])  # Coerced to NaN for imputer
        assert any("non-numeric" in w.lower() for w in warnings)


# ── Test 3: Per-Class Metrics and Confusion Matrices ─────────────────────────


class TestPerClassEvaluationData:
    def test_evaluation_csv_structure(self, label_classes):
        csv_path = PROJECT_ROOT / "captures" / "evaluation" / "ea_ids_per_class_comparison.csv"
        assert csv_path.exists()

        df = pd.read_csv(csv_path)
        assert len(df) == 25
        assert set(df["class"].tolist()) == set(label_classes)

        for mode in ["Decision Tree", "Random Forest", "DT + RF Cascade (T=3)", "Original DNN", "Class-Weighted DNN"]:
            assert f"{mode}_precision" in df.columns
            assert f"{mode}_recall" in df.columns
            assert f"{mode}_f1" in df.columns

    def test_confusion_matrices_json_structure(self, label_classes):
        json_path = PROJECT_ROOT / "captures" / "evaluation" / "ea_ids_confusion_matrices.json"
        assert json_path.exists()

        with open(json_path, "r") as f:
            cms = json.load(f)

        for mode in ["Decision Tree", "Random Forest", "DT + RF Cascade (T=3)", "Original DNN", "Class-Weighted DNN"]:
            assert mode in cms
            arr = np.array(cms[mode])
            assert arr.shape == (25, 25)
            assert (arr >= 0).all()


# ── Test 4: App Consistency (79-Features / 25-Classes) ───────────────────────


class TestAppConsistency:
    def test_app_uses_project_relative_rf_artifact(self):
        rf_path = resolve_rf_model_path(project_root=PROJECT_ROOT)
        assert rf_path is not None
        assert rf_path.exists()
        assert "EA_IDS_Local_Transfer" not in str(rf_path)
        assert rf_path == PROJECT_ROOT / "models" / "ea_ids" / "random_forest_baseline.joblib"

    def test_app_source_metadata_consistency(self):
        with open(PROJECT_ROOT / "app.py", "r", encoding="utf-8") as f:
            app_code = f.read()

        assert "79 features" in app_code
        assert "25 classes" in app_code
        assert "random_forest_baseline.joblib" in app_code
        assert "EA_IDS_Local_Transfer" not in app_code
        assert "unavailable" not in app_code.lower() or "not available" not in app_code.lower()


# ── Test 5: PCAP Replay Remains Functional ───────────────────────────────────


class TestPcapReplayFunctional:
    def test_sample_pcap_replay(self):
        pcap_path = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        assert pcap_path.exists()

        log_df, summary = run_pcap_replay(
            input_path=pcap_path,
            mode="tree",
            threshold=3,
            project_root=PROJECT_ROOT,
        )

        assert isinstance(log_df, pd.DataFrame)
        assert len(log_df) > 0
        assert "predicted_label" in log_df.columns
        assert summary["total_flows"] == len(log_df)
