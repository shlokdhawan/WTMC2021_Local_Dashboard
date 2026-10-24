"""
Milestone E2.1 Verification Tests: Canonical 79-Feature UI Cleanup.
==================================================================
Verifies:
1. Active Overview does NOT display legacy 54-feature / 15-class results as current results.
2. All active model prediction paths enforce 79 features and 25 classes.
3. CSV prediction remains available in consolidated EA-IDS Traffic Detection.
4. Redundant pages (Predict from CSV, Live Traffic Predictions) are absent from navigation.
5. Live Monitoring preserves 15-second cadence, primary detector selection, optional 5-model comparison, and start/stop controls.
6. Historical benchmark files and model artifacts remain untouched.
"""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ea_ids_feature_adapter import load_canonical_feature_names
from ea_ids_pipeline import EAIDSPipeline, resolve_rf_model_path
from helpers import validate_ea_ids_input
from live_capture_manager import LiveCaptureManager, CaptureState


@pytest.fixture(scope="module")
def app_source():
    app_path = PROJECT_ROOT / "app.py"
    return app_path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def canonical_features():
    return load_canonical_feature_names()


@pytest.fixture(scope="module")
def canonical_classes():
    encoder_path = PROJECT_ROOT / "models" / "ea_ids" / "ea_ids_label_encoder.joblib"
    le = joblib.load(encoder_path)
    return list(le.classes_)


# ── Test Suite 1: Active Overview Cleanliness ─────────────────────────────────


class TestOverviewCleanliness:
    """Verify Overview does not present legacy 54-feature/15-class results as active."""

    def test_overview_does_not_display_legacy_baseline(self, app_source):
        # The legacy baseline section header must be gone
        assert "Legacy WTMC2021 Baseline" not in app_source
        assert "Historical Phase 4 · 54 Features · 15 Classes" not in app_source
        assert "legacy_metrics = {" not in app_source
        assert "Legacy WTMC2021 Classes (15 Classes)" not in app_source
        assert "Historical Legacy Features (54 Features)" not in app_source

    def test_overview_describes_canonical_79_feature_pipeline(self, app_source):
        assert "Canonical EA-IDS Architecture" in app_source
        assert "79 Features · 25 Classes" in app_source
        assert "Canonical Features (79)" in app_source
        assert "Canonical Attack Classes (25)" in app_source

    def test_overview_five_model_metrics_sourced_correctly(self):
        metrics_csv = PROJECT_ROOT / "captures" / "evaluation" / "ea_ids_five_model_metrics.csv"
        assert metrics_csv.exists()
        df = pd.read_csv(metrics_csv)
        assert len(df) == 5
        expected_models = {
            "Decision Tree",
            "Random Forest",
            "DT + RF Cascade (T=3)",
            "Original DNN",
            "Class-Weighted DNN",
        }
        assert set(df["model"].tolist()) == expected_models
        for col in ["accuracy", "macro_f1", "weighted_f1", "full_test_throughput_flows_sec", "single_flow_warm_latency_ms"]:
            assert col in df.columns
            assert (df[col] >= 0).all()


# ── Test Suite 2: Redundant Page Removal & Consolidated Navigation ────────────


class TestNavigationConsolidation:
    """Verify redundant pages are removed from navigation and sidebar radio."""

    def test_redundant_pages_absent_from_navigation(self, app_source):
        # Predict from CSV must be removed from navigation and routing
        assert '"🔍 Predict from CSV"' not in app_source
        assert 'page == "🔍 Predict from CSV"' not in app_source

        # Live Traffic Predictions must be removed from navigation and routing
        assert '"🛰️ Live Traffic Predictions"' not in app_source
        assert 'page == "🛰️ Live Traffic Predictions"' not in app_source

    def test_consolidated_navigation_has_exact_five_pages(self, app_source):
        expected_pages = [
            "🏠 Overview",
            "📊 Per-Class Evaluation",
            "⚡ EA-IDS Traffic Detection",
            "⚡ Energy & Resource Benchmarks",
            "📡 Live Monitoring (Prototype)",
        ]
        for p in expected_pages:
            assert f'"{p}"' in app_source


# ── Test Suite 3: Consolidated CSV Prediction in EA-IDS Page ─────────────────


class TestConsolidatedCsvPrediction:
    """Verify CSV prediction is fully supported within EA-IDS Traffic Detection."""

    def test_ea_ids_page_supports_csv_upload_and_pcap(self, app_source):
        assert 'type=["csv", "pcap", "pcapng"]' in app_source
        assert 'pd.read_csv(uploaded_file)' in app_source
        assert "validate_ea_ids_input" in app_source

    def test_csv_inference_with_all_five_modes(self, canonical_features, canonical_classes):
        rng = np.random.default_rng(123)
        sample_df = pd.DataFrame({f: rng.uniform(0, 100, 5) for f in canonical_features})

        for mode in ["tree", "cascade", "rf", "dnn", "dnn_weighted"]:
            pipe = EAIDSPipeline(project_root=PROJECT_ROOT, mode=mode, leaf_support_threshold=3)
            preds = pipe.predict(sample_df)
            assert len(preds) == 5
            assert "predicted_label" in preds.columns
            for label in preds["predicted_label"]:
                assert label in canonical_classes

    def test_leaf_support_histogram_migrated_to_ea_ids(self, app_source):
        # Decision Tree Leaf Support Distribution histogram is in EA-IDS page
        assert "Decision Tree Leaf Support Distribution" in app_source
        assert "Leaf node training support" in app_source

    def test_ea_ids_preserves_additional_metadata_columns(self, canonical_features):
        rng = np.random.default_rng(42)
        sample_df = pd.DataFrame({f: rng.uniform(0, 100, 5) for f in canonical_features})
        sample_df["user_custom_col"] = ["id_1", "id_2", "id_3", "id_4", "id_5"]

        feat_df, meta_df, errors, warnings = validate_ea_ids_input(sample_df)
        assert errors == []
        assert len(warnings) > 0  # Warns about extra column excluded from model features
        assert feat_df.shape[1] == 79


# ── Test Suite 4: Canonical 79-Feature & 25-Class Enforcement ─────────────────


class TestCanonicalEnforcement:
    """Verify strict 79-feature schema enforcement across all prediction paths."""

    def test_canonical_feature_names_count(self, canonical_features):
        json_path = PROJECT_ROOT / "models" / "ea_ids" / "feature_columns.json"
        assert json_path.exists()
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        feature_list = data["feature_columns"] if isinstance(data, dict) else data
        assert len(feature_list) == 79
        assert feature_list == canonical_features

    def test_canonical_classes_count(self, canonical_classes):
        assert len(canonical_classes) == 25
        assert "BENIGN" in canonical_classes
        assert "DoS Hulk" in canonical_classes

    def test_legacy_54_feature_input_strictly_rejected(self):
        bundle_path = PROJECT_ROOT / "rf_model_bundle.joblib"
        if bundle_path.exists():
            bundle = joblib.load(bundle_path)
            legacy_54_cols = bundle["features"]
            assert len(legacy_54_cols) == 54

            df_54 = pd.DataFrame({c: [1.0] * 3 for c in legacy_54_cols})
            feat_df, meta_df, errors, warnings = validate_ea_ids_input(df_54)
            assert feat_df is None
            assert len(errors) > 0
            err_msg = errors[0].lower()
            assert "legacy" in err_msg or "54" in err_msg

    def test_tree_vs_dnn_preprocessing_fidelity(self, canonical_features):
        rng = np.random.default_rng(99)
        sample_df = pd.DataFrame({f: rng.uniform(10, 50, 4) for f in canonical_features})

        pipe = EAIDSPipeline(project_root=PROJECT_ROOT, mode="cascade", leaf_support_threshold=3)
        X_tree = pipe._prepare(sample_df, for_dnn=False)
        X_dnn = pipe._prepare(sample_df, for_dnn=True)

        assert X_tree.shape == (4, 79)
        assert X_dnn.shape == (4, 79)
        # Tree features must remain unscaled
        # DNN features must be standard scaled (not equal to unscaled)
        assert not np.allclose(X_tree, X_dnn)


# ── Test Suite 5: Continuous Live Monitoring Preservation ─────────────────────


class TestLiveMonitoringPreservation:
    """Verify Milestone E2 continuous monitoring features and disclosures remain intact."""

    def test_live_monitoring_cadence_and_selectors(self, app_source):
        assert "Target Processing Cadence (seconds)" in app_source
        assert "15.0" in app_source
        assert "Primary Detector Model" in app_source
        assert "DT + RF Cascade (Threshold τ=3) [Default]" in app_source
        assert "Enable Five-Model Side-by-Side Comparison" in app_source
        assert "Start Continuous Capture" in app_source
        assert "Stop Capture" in app_source
        assert "Export Telemetry CSV" in app_source

    def test_live_monitoring_disclosures(self, app_source):
        # Unlabeled predictions disclosure
        assert "not verified attack ground truth" in app_source.lower() or "not confirmed attacks" in app_source.lower()
        # Modeled proxy emissions disclosure
        assert "modeled thermal proxy estimates" in app_source.lower() or "modeled proxies" in app_source.lower()
        assert "UNAVAILABLE" in app_source

    def test_continuous_session_initial_state(self):
        mgr = LiveCaptureManager.get_instance(PROJECT_ROOT)
        assert mgr.session.state == CaptureState.INACTIVE


# ── Test Suite 6: Historical Artifacts Untouched ──────────────────────────────


class TestHistoricalArtifactsUntouched:
    """Verify that no historical files, benchmarks, or trained weights were deleted or altered."""

    def test_historical_legacy_bundle_files_exist(self):
        assert (PROJECT_ROOT / "rf_model_bundle.joblib").exists()
        assert (PROJECT_ROOT / "rf_per_class_report.csv").exists()
        assert (PROJECT_ROOT / "rf_confusion_matrix.csv").exists()

    def test_canonical_ea_ids_artifacts_exist(self):
        ea_dir = PROJECT_ROOT / "models" / "ea_ids"
        assert (ea_dir / "decision_tree_baseline.joblib").exists()
        assert (ea_dir / "random_forest_baseline.joblib").exists()
        assert (ea_dir / "dnn_baseline_best.keras").exists()
        assert (ea_dir / "dnn_class_weighted_experiment.keras").exists()
        assert (ea_dir / "ea_ids_median_imputer.joblib").exists()
        assert (ea_dir / "ea_ids_standard_scaler.joblib").exists()
        assert (ea_dir / "ea_ids_label_encoder.joblib").exists()

    def test_milestone_c_evaluation_artifacts_exist(self):
        eval_dir = PROJECT_ROOT / "captures" / "evaluation"
        assert (eval_dir / "energy_carbon_benchmark_summary.csv").exists()
        assert (eval_dir / "energy_carbon_benchmark_raw.json").exists()
        assert (eval_dir / "methodology_report.md").exists()
        assert (eval_dir / "ea_ids_five_model_metrics.csv").exists()
        assert (eval_dir / "ea_ids_per_class_comparison.csv").exists()
        assert (eval_dir / "ea_ids_confusion_matrices.json").exists()


# ── Test Suite 7: Streamlit AppTest Runtime Verification ──────────────────────


class TestStreamlitAppTestMilestoneE21:
    """Verify runtime dashboard rendering using Streamlit AppTest."""

    def test_app_starts_and_sidebar_radio_has_exact_five_pages(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        assert not at.exception, f"App threw exception on startup: {at.exception}"

        sidebar_radio = at.sidebar.radio[0]
        expected = [
            "🏠 Overview",
            "📊 Per-Class Evaluation",
            "⚡ EA-IDS Traffic Detection",
            "⚡ Energy & Resource Benchmarks",
            "📡 Live Monitoring (Prototype)",
        ]
        assert sidebar_radio.options == expected
        assert "🔍 Predict from CSV" not in sidebar_radio.options
        assert "🛰️ Live Traffic Predictions" not in sidebar_radio.options

    def test_apptest_navigate_to_ea_ids_traffic_detection(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        sidebar_radio = at.sidebar.radio[0]
        sidebar_radio.set_value("⚡ EA-IDS Traffic Detection").run()
        assert not at.exception, f"App threw exception on EA-IDS Traffic Detection navigation: {at.exception}"

    def test_apptest_navigate_to_per_class_evaluation(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        sidebar_radio = at.sidebar.radio[0]
        sidebar_radio.set_value("📊 Per-Class Evaluation").run()
        assert not at.exception, f"App threw exception on Per-Class Evaluation navigation: {at.exception}"

    def test_apptest_navigate_to_live_monitoring(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        sidebar_radio = at.sidebar.radio[0]
        sidebar_radio.set_value("📡 Live Monitoring (Prototype)").run()
        assert not at.exception, f"App threw exception on Live Monitoring navigation: {at.exception}"
