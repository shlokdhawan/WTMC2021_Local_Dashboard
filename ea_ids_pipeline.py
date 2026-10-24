"""
EA-IDS Inference Pipeline
=========================
Inference pipeline for the EA-IDS Decision Tree (efficiency baseline),
DT + RF cascade, and two DNN models, supporting the 79-feature CICIDS2017 schema.
"""

import json
import time
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd

# Lazy-loaded TensorFlow/Keras for DNN modes
_tf = None
_dnn_model_cache = {}


def _load_tensorflow():
    """Lazy-load TensorFlow only when a DNN mode is used."""
    global _tf
    if _tf is None:
        try:
            import tensorflow as tf
            _tf = tf
        except ImportError as exc:
            raise ImportError(
                "TensorFlow is required for EA-IDS DNN inference, but is not installed in the "
                "active Python environment. To enable DNN modes, install a compatible version "
                "(e.g., pip install 'tensorflow>=2.16.0,<2.23.0')."
            ) from exc
    return _tf


def _load_dnn_cached(model_path: Path):
    """Load a Keras DNN model with caching to avoid reloading on every call."""
    model_key = str(model_path.resolve())
    if model_key not in _dnn_model_cache:
        tf = _load_tensorflow()
        _dnn_model_cache[model_key] = tf.keras.models.load_model(model_path)
    return _dnn_model_cache[model_key]


class EAIDSPipeline:
    """Inference pipeline for EA-IDS Decision Tree, Random Forest, cascade, and DNNs."""

    def __init__(
        self,
        project_root: Optional[Union[str, Path]] = None,
        mode: str = "tree",
        leaf_support_threshold: int = 3,
        model_dir: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        rf_model: Optional[object] = None,
    ):
        if project_root is None:
            self.root = Path(__file__).resolve().parent
        else:
            self.root = Path(project_root)

        self.mode = mode
        self.threshold = int(leaf_support_threshold)

        if self.mode not in {"tree", "cascade", "rf", "dnn", "dnn_weighted"}:
            raise ValueError("mode must be 'tree', 'cascade', 'rf', 'dnn', or 'dnn_weighted'")

        # Resolve model directory
        if model_dir is not None:
            resolved_model_dir = Path(model_dir)
        elif (self.root / "models" / "ea_ids").exists():
            resolved_model_dir = self.root / "models" / "ea_ids"
        elif (self.root / "04_Trained_Models").exists():
            resolved_model_dir = self.root / "04_Trained_Models"
        else:
            resolved_model_dir = self.root

        # Resolve feature definitions directory
        if data_dir is not None:
            resolved_data_dir = Path(data_dir)
        elif (resolved_model_dir / "feature_columns.json").exists():
            resolved_data_dir = resolved_model_dir
        elif (self.root / "03_Dataset_Cleaned" / "model_ready").exists():
            resolved_data_dir = self.root / "03_Dataset_Cleaned" / "model_ready"
        else:
            resolved_data_dir = resolved_model_dir

        # Load models based on mode
        self.tree = None
        self.rf = None
        self._dnn = None
        self.dnn_path = None

        if self.mode in {"tree", "cascade"}:
            self.tree = joblib.load(
                resolved_model_dir / "decision_tree_baseline.joblib"
            )

        if self.mode in {"cascade", "rf"}:
            if rf_model is not None:
                self.rf = rf_model
            else:
                rf_path = resolved_model_dir / "random_forest_baseline.joblib"
                if not rf_path.exists():
                    raise FileNotFoundError(
                        f"Mode '{self.mode}' requires random_forest_baseline.joblib, but it was not found "
                        f"in {resolved_model_dir}. Use mode='tree' for lightweight execution."
                    )
                self.rf = joblib.load(rf_path)

        if self.mode in {"dnn", "dnn_weighted"}:
            dnn_filename = (
                "dnn_baseline_best.keras" if self.mode == "dnn"
                else "dnn_class_weighted_experiment.keras"
            )
            dnn_path = resolved_model_dir / dnn_filename
            if not dnn_path.exists():
                raise FileNotFoundError(
                    f"DNN model not found: {dnn_path}"
                )
            self.dnn_path = dnn_path

        self.imputer = joblib.load(
            resolved_model_dir / "ea_ids_median_imputer.joblib"
        )
        self.scaler = joblib.load(
            resolved_model_dir / "ea_ids_standard_scaler.joblib"
        )
        self.encoder = joblib.load(
            resolved_model_dir / "ea_ids_label_encoder.joblib"
        )

        with open(resolved_data_dir / "feature_columns.json", "r") as f:
            self.feature_columns = json.load(f)

        # Support common JSON representations of the feature list.
        if isinstance(self.feature_columns, dict):
            if "feature_columns" in self.feature_columns:
                self.feature_columns = self.feature_columns["feature_columns"]
            elif "features" in self.feature_columns:
                self.feature_columns = self.feature_columns["features"]
            else:
                raise ValueError(
                    "Unrecognized feature_columns.json structure"
                )

        if not isinstance(self.feature_columns, list):
            raise ValueError("Feature columns must be a JSON list")

    @property
    def dnn(self):
        """Lazily load and cache the Keras DNN model on first access."""
        if self.mode not in {"dnn", "dnn_weighted"}:
            return None
        if self._dnn is None and self.dnn_path is not None:
            self._dnn = _load_dnn_cached(self.dnn_path)
        return self._dnn

    def _prepare(self, frame: pd.DataFrame, for_dnn: bool = False) -> np.ndarray:
        """Prepare features for inference.

        Parameters
        ----------
        frame : pd.DataFrame
            Input DataFrame with 79 EA-IDS features.
        for_dnn : bool
            If True, apply imputation + scaling (DNN preprocessing).
            If False, apply imputation only (tree/RF preprocessing).

        Returns
        -------
        np.ndarray
            Preprocessed feature array ready for model inference.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        missing = [
            c for c in self.feature_columns if c not in frame.columns
        ]
        if missing:
            raise ValueError(
                f"Input is missing {len(missing)} required features: "
                f"{missing[:10]}"
            )

        # Preserve the training feature order; ignore extra columns.
        X = frame.loc[:, self.feature_columns].copy()

        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        X = X.replace([np.inf, -np.inf], np.nan)

        # Impute missing values using the fitted median imputer
        X_imputed = self.imputer.transform(X)

        # DNNs were trained on scaled features; trees were not
        if for_dnn:
            X_scaled = self.scaler.transform(X_imputed)
            return X_scaled
        else:
            return X_imputed

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Run inference using the configured model mode.

        Parameters
        ----------
        frame : pd.DataFrame
            DataFrame containing all 79 EA-IDS feature columns.

        Returns
        -------
        pd.DataFrame
            Results with predicted_label, model_name, inference_seconds, per_flow_latency_ms.
            Tree/cascade modes also include: initial_tree_label, leaf_support, routed_to_random_forest.
        """
        start_prep = time.perf_counter()

        if self.mode in {"dnn", "dnn_weighted"}:
            # DNN preprocessing: impute + scale
            X = self._prepare(frame, for_dnn=True)
            prep_time = time.perf_counter() - start_prep

            # DNN inference
            start_inference = time.perf_counter()
            proba = self.dnn.predict(X, verbose=0)
            final_pred = np.argmax(proba, axis=1)
            inference_time = time.perf_counter() - start_inference

            # Validate output shape
            if proba.shape[1] != 25:
                raise ValueError(
                    f"DNN output shape {proba.shape} does not match expected 25 classes"
                )

            # Convert to labels
            labels = self.encoder.inverse_transform(final_pred)

            total_time = prep_time + inference_time
            num_samples = max(1, len(frame))
            per_flow_ms = (total_time / num_samples) * 1000.0

            model_name = "DNN Baseline" if self.mode == "dnn" else "DNN Class-Weighted"

            return pd.DataFrame({
                "predicted_label": labels,
                "model_name": model_name,
                "preprocessing_seconds": prep_time,
                "inference_seconds": inference_time,
                "total_seconds": total_time,
                "per_flow_latency_ms": per_flow_ms,
                # Compatibility field for dashboard metrics
                "batch_inference_seconds": total_time,
            })

        else:
            # Tree/RF preprocessing: impute only (no scaling)
            X = self._prepare(frame, for_dnn=False)
            prep_time = time.perf_counter() - start_prep

            start_inference = time.perf_counter()

            if self.mode == "rf":
                final_pred = self.rf.predict(X)
                routed = np.ones(len(frame), dtype=bool)
                model_name = "Random Forest"
                tree_pred = None
                leaf_support = np.zeros(len(frame), dtype=int)
                initial_tree_labels = [None] * len(frame)
            elif self.mode == "cascade":
                tree_pred = self.tree.predict(X)
                leaf_ids = self.tree.apply(X)
                leaf_support = self.tree.tree_.n_node_samples[leaf_ids]
                final_pred = tree_pred.copy()
                routed = leaf_support <= self.threshold
                if routed.any():
                    final_pred[routed] = self.rf.predict(X[routed])
                model_name = "DT + RF Cascade"
                initial_tree_labels = self.encoder.inverse_transform(
                    np.asarray(tree_pred, dtype=int)
                )
            else:
                tree_pred = self.tree.predict(X)
                leaf_ids = self.tree.apply(X)
                leaf_support = self.tree.tree_.n_node_samples[leaf_ids]
                final_pred = tree_pred
                routed = np.zeros(len(frame), dtype=bool)
                model_name = "Decision Tree"
                initial_tree_labels = self.encoder.inverse_transform(
                    np.asarray(tree_pred, dtype=int)
                )

            inference_time = time.perf_counter() - start_inference

            labels = self.encoder.inverse_transform(
                np.asarray(final_pred, dtype=int)
            )

            total_time = prep_time + inference_time
            num_samples = max(1, len(frame))
            per_flow_ms = (total_time / num_samples) * 1000.0

            return pd.DataFrame({
                "predicted_label": labels,
                "model_name": model_name,
                "initial_tree_label": initial_tree_labels,
                "leaf_support": leaf_support,
                "routed_to_random_forest": routed,
                "preprocessing_seconds": prep_time,
                "inference_seconds": inference_time,
                "total_seconds": total_time,
                "per_flow_latency_ms": per_flow_ms,
                # Legacy field for backward compatibility
                "batch_inference_seconds": total_time,
            })


def resolve_rf_model_path(
    project_root: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Resolve path to random_forest_baseline.joblib relative to project root or specified model dir."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent
    if model_dir is not None:
        p = Path(model_dir) / "random_forest_baseline.joblib"
        if p.exists():
            return p
    repo_p = root / "models" / "ea_ids" / "random_forest_baseline.joblib"
    if repo_p.exists():
        return repo_p
    return None
