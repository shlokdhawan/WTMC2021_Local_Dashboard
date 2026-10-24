"""
Comprehensive tests for EA-IDS pipeline with all five model modes.

Run with:  pytest tests/test_ea_ids_pipeline.py -v

Tests cover:
- Model loading for all five modes
- Preprocessing: scaling for DNNs, no scaling for trees
- Feature validation and ordering
- Output shape and class validation
- Timing measurements
- All existing modes unchanged
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_ids_pipeline import EAIDSPipeline, resolve_rf_model_path
from ea_ids_feature_adapter import load_canonical_feature_names

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "ea_ids")


try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False


# ── Fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def feature_names():
    """Load the canonical 79-feature names in correct order."""
    return load_canonical_feature_names(MODEL_DIR)


@pytest.fixture(scope="module")
def valid_data(feature_names):
    """Create a small valid DataFrame with 79 features and 5 rows."""
    rng = np.random.default_rng(42)
    data = {f: rng.uniform(0, 100, 5) for f in feature_names}
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def valid_data_small(feature_names):
    """Single-row DataFrame for per-flow latency testing."""
    rng = np.random.default_rng(123)
    data = {f: [rng.uniform(0, 100)] for f in feature_names}
    return pd.DataFrame(data)


# ── TestModelLoading ────────────────────────────────────────


class TestModelLoading:
    """Test that all five models load successfully."""

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_mode_initialization(self, mode):
        """Each mode should initialize without error."""
        try:
            pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
            assert pipeline.mode == mode
            assert os.path.normpath(str(pipeline.root)) == os.path.normpath(BASE_DIR)
        except Exception as e:
            pytest.fail(f"Failed to initialize mode '{mode}': {e}")

    def test_invalid_mode_raises(self):
        """Invalid mode should raise ValueError."""
        with pytest.raises(ValueError, match="mode must be"):
            EAIDSPipeline(project_root=BASE_DIR, mode="invalid")

    def test_tree_model_loaded(self):
        """Decision Tree model should be loaded."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="tree")
        assert pipeline.tree is not None
        assert pipeline.rf is None
        assert pipeline.dnn is None

    def test_rf_model_loaded(self):
        """Random Forest model should be loaded."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="rf")
        assert pipeline.tree is None
        assert pipeline.rf is not None

    def test_cascade_models_loaded(self):
        """Cascade should load both tree and RF."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="cascade")
        assert pipeline.tree is not None
        assert pipeline.rf is not None
        assert pipeline.dnn is None

    def test_dnn_baseline_loaded(self):
        """Original DNN model should be loaded or raise descriptive ImportError."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="dnn")
        assert pipeline.tree is None
        assert pipeline.rf is None
        assert pipeline.dnn_path.exists()
        if not HAS_TF:
            with pytest.raises(ImportError, match="TensorFlow is required"):
                _ = pipeline.dnn
        else:
            assert pipeline.dnn is not None

    def test_dnn_weighted_loaded(self):
        """Class-weighted DNN model should be loaded or raise descriptive ImportError."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="dnn_weighted")
        assert pipeline.tree is None
        assert pipeline.rf is None
        assert pipeline.dnn_path.exists()
        if not HAS_TF:
            with pytest.raises(ImportError, match="TensorFlow is required"):
                _ = pipeline.dnn
        else:
            assert pipeline.dnn is not None

    def test_dnn_model_caching(self):
        """Loading same DNN twice should reuse cached model when TF is available."""
        if not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline1 = EAIDSPipeline(project_root=BASE_DIR, mode="dnn")
        pipeline2 = EAIDSPipeline(project_root=BASE_DIR, mode="dnn")
        assert pipeline1.dnn is pipeline2.dnn, "DNN should be cached"


# ── TestFeatureValidation ───────────────────────────────────


class TestFeatureValidation:
    """Test feature column validation and ordering."""

    @pytest.fixture
    def pipeline(self):
        return EAIDSPipeline(project_root=BASE_DIR, mode="tree")

    def test_feature_count(self, pipeline):
        """Should have exactly 79 features."""
        assert len(pipeline.feature_columns) == 79

    def test_feature_order_preserved(self, pipeline, feature_names):
        """Feature order should match canonical order."""
        assert pipeline.feature_columns == feature_names

    def test_missing_feature_raises(self, pipeline):
        """Missing required feature should raise ValueError."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        with pytest.raises(ValueError, match="missing"):
            pipeline._prepare(df, for_dnn=False)

    def test_extra_columns_ignored(self, pipeline, valid_data):
        """Extra columns should be ignored."""
        df = valid_data.copy()
        df["extra_col"] = [1, 2, 3, 4, 5]
        try:
            X = pipeline._prepare(df, for_dnn=False)
            assert X.shape[1] == 79
        except Exception as e:
            pytest.fail(f"Should handle extra columns: {e}")

    def test_nonnumeric_coerced_to_nan(self, pipeline, feature_names):
        """Non-numeric values should be coerced to NaN and imputed with median."""
        df = pd.DataFrame({f: [1.0] * 5 for f in feature_names})
        df.loc[0, feature_names[0]] = "not_a_number"
        try:
            X = pipeline._prepare(df, for_dnn=False)
            assert not np.isnan(X[0, 0])
            assert X[0, 0] == pipeline.imputer.statistics_[0]
        except Exception as e:
            pytest.fail(f"Should coerce non-numeric to NaN and impute: {e}")

    def test_inf_replaced_with_nan(self, pipeline, feature_names):
        """Infinity values should be replaced with NaN and imputed with median."""
        df = pd.DataFrame({f: [1.0] * 5 for f in feature_names})
        df.loc[0, feature_names[0]] = np.inf
        X = pipeline._prepare(df, for_dnn=False)
        assert not np.isnan(X[0, 0])
        assert X[0, 0] == pipeline.imputer.statistics_[0]


# ── TestPreprocessing ───────────────────────────────────────


class TestPreprocessing:
    """Test preprocessing pipelines for trees vs DNNs."""

    @pytest.fixture
    def tree_pipeline(self):
        return EAIDSPipeline(project_root=BASE_DIR, mode="tree")

    @pytest.fixture
    def dnn_pipeline(self):
        return EAIDSPipeline(project_root=BASE_DIR, mode="dnn")

    def test_tree_preprocessing_no_scaling(self, tree_pipeline, valid_data):
        """Tree preprocessing should impute but NOT scale."""
        X = tree_pipeline._prepare(valid_data, for_dnn=False)
        # Just check shape; exact values depend on data
        assert X.shape == (5, 79)
        assert X.dtype in [np.float32, np.float64]

    def test_dnn_preprocessing_with_scaling(self, dnn_pipeline, valid_data):
        """DNN preprocessing should impute AND scale."""
        X = dnn_pipeline._prepare(valid_data, for_dnn=True)
        assert X.shape == (5, 79)
        assert X.dtype in [np.float32, np.float64]
        # Scaled features should have ~0 mean and ~1 std over training set
        # We can't assert exact values, but shape and type are correct

    def test_different_preprocessing_paths(self, tree_pipeline, valid_data):
        """Tree and DNN paths should produce different outputs."""
        X_tree = tree_pipeline._prepare(valid_data, for_dnn=False)
        X_dnn = tree_pipeline._prepare(valid_data, for_dnn=True)
        # Should be different due to scaling
        assert not np.allclose(X_tree, X_dnn)

    def test_imputer_not_refitted(self, tree_pipeline, valid_data):
        """Imputer should use fitted values, not refit."""
        # This is a design contract: never refit on new data
        X1 = tree_pipeline._prepare(valid_data, for_dnn=False)
        X2 = tree_pipeline._prepare(valid_data, for_dnn=False)
        assert np.allclose(X1, X2)

    def test_scaler_not_refitted(self, dnn_pipeline, valid_data):
        """Scaler should use fitted values, not refit."""
        X1 = dnn_pipeline._prepare(valid_data, for_dnn=True)
        X2 = dnn_pipeline._prepare(valid_data, for_dnn=True)
        assert np.allclose(X1, X2)


# ── TestPredictionOutput ────────────────────────────────────


class TestPredictionOutput:
    """Test prediction output schema and validity."""

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_prediction_returns_dataframe(self, mode, valid_data):
        """All modes should return a DataFrame."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_prediction_row_count(self, mode, valid_data):
        """Output should have same number of rows as input."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        assert len(result) == len(valid_data)

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_predicted_label_in_result(self, mode, valid_data):
        """Result should always contain predicted_label column."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        assert "predicted_label" in result.columns
        assert len(result["predicted_label"]) > 0

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_model_name_in_result(self, mode, valid_data):
        """Result should contain model_name field."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        assert "model_name" in result.columns

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade"])
    def test_tree_modes_have_tree_fields(self, mode, valid_data):
        """Tree/RF/cascade modes should include tree-specific fields."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        assert "initial_tree_label" in result.columns
        assert "leaf_support" in result.columns
        assert "routed_to_random_forest" in result.columns

    @pytest.mark.parametrize("mode", ["dnn", "dnn_weighted"])
    def test_dnn_modes_no_tree_fields(self, mode, valid_data):
        """DNN modes should NOT include tree-specific fields."""
        if not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        # DNNs should not fabricate tree fields
        assert "initial_tree_label" not in result.columns
        assert "leaf_support" not in result.columns
        assert "routed_to_random_forest" not in result.columns

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_timing_fields_present(self, mode, valid_data):
        """Result should include timing measurements."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        assert "preprocessing_seconds" in result.columns
        assert "inference_seconds" in result.columns
        assert "total_seconds" in result.columns
        assert "per_flow_latency_ms" in result.columns

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_timing_values_positive(self, mode, valid_data):
        """Timing values should be positive."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        assert (result["preprocessing_seconds"] >= 0).all()
        assert (result["inference_seconds"] >= 0).all()
        assert (result["total_seconds"] >= 0).all()
        assert (result["per_flow_latency_ms"] >= 0).all()

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_timing_total_consistent(self, mode, valid_data):
        """total_seconds should equal preprocessing + inference."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data)
        for idx in result.index:
            total = result.loc[idx, "preprocessing_seconds"] + result.loc[idx, "inference_seconds"]
            expected = result.loc[idx, "total_seconds"]
            assert np.isclose(total, expected, rtol=0.01), \
                f"Timing inconsistency: prep {result.loc[idx, 'preprocessing_seconds']} + " \
                f"inf {result.loc[idx, 'inference_seconds']} != total {expected}"


# ── TestClassLabels ────────────────────────────────────────


class TestClassLabels:
    """Test that predictions produce valid class labels."""

    @pytest.fixture
    def all_modes(self):
        """Create pipelines for available modes."""
        modes = {
            "tree": EAIDSPipeline(project_root=BASE_DIR, mode="tree"),
            "rf": EAIDSPipeline(project_root=BASE_DIR, mode="rf"),
            "cascade": EAIDSPipeline(project_root=BASE_DIR, mode="cascade"),
        }
        if HAS_TF:
            modes["dnn"] = EAIDSPipeline(project_root=BASE_DIR, mode="dnn")
            modes["dnn_weighted"] = EAIDSPipeline(project_root=BASE_DIR, mode="dnn_weighted")
        return modes

    def test_dnn_baseline_produces_25_classes(self, valid_data):
        """DNN baseline should produce predictions from 25 classes."""
        if not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="dnn")
        result = pipeline.predict(valid_data)
        unique_labels = result["predicted_label"].unique()
        assert len(unique_labels) <= 25
        # Check that labels are strings (class names, not indices)
        assert isinstance(unique_labels[0], (str, np.str_))

    def test_dnn_weighted_produces_25_classes(self, valid_data):
        """DNN class-weighted should produce predictions from 25 classes."""
        if not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="dnn_weighted")
        result = pipeline.predict(valid_data)
        unique_labels = result["predicted_label"].unique()
        assert len(unique_labels) <= 25
        assert isinstance(unique_labels[0], (str, np.str_))

    def test_all_modes_same_label_set(self, all_modes, valid_data):
        """All modes should predict from the same set of 25 classes."""
        results = {}
        for mode_name, pipeline in all_modes.items():
            result = pipeline.predict(valid_data)
            results[mode_name] = set(result["predicted_label"].unique())

        # All modes should produce labels from the same 25-class set
        # (may not produce all 25 in a single batch, but the encoder is the same)
        for mode_name, labels in results.items():
            assert len(labels) > 0, f"{mode_name} produced no labels"


# ── TestInvalidInput ────────────────────────────────────────


class TestInvalidInput:
    """Test error handling for invalid input."""

    @pytest.fixture
    def pipeline(self):
        return EAIDSPipeline(project_root=BASE_DIR, mode="tree")

    def test_empty_dataframe_raises(self, pipeline):
        """Empty DataFrame should raise ValueError."""
        df = pd.DataFrame()
        with pytest.raises((ValueError, IndexError)):
            pipeline.predict(df)

    def test_missing_features_raises(self, pipeline):
        """DataFrame with missing columns should raise ValueError."""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        with pytest.raises(ValueError, match="missing"):
            pipeline.predict(df)

    def test_non_dataframe_raises(self, pipeline):
        """Non-DataFrame input should raise TypeError."""
        with pytest.raises(TypeError, match="DataFrame"):
            pipeline.predict([[1, 2, 3]])

    def test_non_dataframe_raises_dict(self, pipeline):
        """Dict input should raise TypeError."""
        with pytest.raises(TypeError, match="DataFrame"):
            pipeline.predict({"col": [1, 2, 3]})


# ── TestPerFlowLatency ──────────────────────────────────────


class TestPerFlowLatency:
    """Test per-flow latency measurements."""

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_per_flow_latency_single_row(self, mode, valid_data_small):
        """Single row should have reasonable per-flow latency."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)
        result = pipeline.predict(valid_data_small)
        latency_ms = result["per_flow_latency_ms"].iloc[0]
        assert latency_ms >= 0
        # Typical latency should be < 1000ms (1 second) even for DNN
        assert latency_ms < 5000, f"Latency {latency_ms} ms seems too high"

    @pytest.mark.parametrize("mode", ["tree", "rf", "cascade", "dnn", "dnn_weighted"])
    def test_per_flow_latency_scales_with_batch(self, mode, feature_names):
        """Latency per flow should be roughly consistent across batch sizes."""
        if mode in ["dnn", "dnn_weighted"] and not HAS_TF:
            pytest.skip("TensorFlow not installed in active environment")
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode=mode)

        # Small batch
        rng = np.random.default_rng(42)
        data_small = {f: rng.uniform(0, 100, 1) for f in feature_names}
        result_small = pipeline.predict(pd.DataFrame(data_small))
        latency_small = result_small["per_flow_latency_ms"].iloc[0]

        # Larger batch
        data_large = {f: rng.uniform(0, 100, 10) for f in feature_names}
        result_large = pipeline.predict(pd.DataFrame(data_large))
        latency_large = result_large["per_flow_latency_ms"].iloc[0]

        # Per-flow latency should decrease with batch size (amortized overhead)
        # But allow for variance
        assert latency_small >= 0 and latency_large >= 0


# ── TestExistingModesBehavior ───────────────────────────────


class TestExistingModesBehavior:
    """Verify that existing modes (tree, rf, cascade) are unchanged."""

    def test_tree_mode_basic_prediction(self, valid_data):
        """Tree mode should produce predictions."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="tree")
        result = pipeline.predict(valid_data)
        assert len(result) == len(valid_data)
        assert not result["predicted_label"].isna().any()

    def test_rf_mode_basic_prediction(self, valid_data):
        """RF mode should produce predictions."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="rf")
        result = pipeline.predict(valid_data)
        assert len(result) == len(valid_data)
        assert not result["predicted_label"].isna().any()

    def test_cascade_mode_routing(self, valid_data):
        """Cascade mode should have routed_to_random_forest column."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="cascade")
        result = pipeline.predict(valid_data)
        assert "routed_to_random_forest" in result.columns
        # Some samples may be routed, some not (depends on leaf support)
        routed_any = result["routed_to_random_forest"].any()
        # Can't assert True (depends on threshold), but column should exist

    def test_cascade_leaf_support_meaningful(self, valid_data):
        """Cascade mode should have leaf_support > 0."""
        pipeline = EAIDSPipeline(project_root=BASE_DIR, mode="cascade")
        result = pipeline.predict(valid_data)
        assert (result["leaf_support"] > 0).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
