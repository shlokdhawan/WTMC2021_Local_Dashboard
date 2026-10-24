"""
evaluate_ea_ids_models.py
Fair 5-Model Benchmark Evaluation for EA-IDS.

Models evaluated on the reconstructed benchmark test split:
  1. Decision Tree (tree)
  2. Random Forest (rf)
  3. DT + RF Cascade (cascade) - threshold tuned on validation split only
  4. DNN Baseline (dnn)
  5. DNN Class-Weighted (dnn_weighted)

Outputs written strictly to captures/evaluation/:
  - ea_ids_five_model_metrics.csv
  - ea_ids_per_class_comparison.csv
  - ea_ids_confusion_matrices.json
  - cascade_validation_tuning.csv
"""

import gc
import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_ROOT / "captures" / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = PROJECT_ROOT / "models" / "ea_ids"
TRANSFER_MODEL_DIR = Path.home() / "Downloads" / "EA_IDS_Local_Transfer" / "04_Trained_Models"
DATASET_DIR = Path.home() / "Downloads" / "dataset"


def load_dataset_and_indices():
    """Load reconstructed dataset and frozen split indices."""
    day_order = [
        "Monday-WorkingHours.csv",
        "Tuesday-WorkingHours.csv",
        "Wednesday-WorkingHours.csv",
        "Thursday-WorkingHours.csv",
        "Friday-WorkingHours.csv",
    ]
    dfs = [pd.read_csv(DATASET_DIR / fname) for fname in day_order]
    comb = pd.concat(dfs, ignore_index=True)
    clean = comb.drop_duplicates(ignore_index=True)

    with open(MODEL_DIR / "feature_columns.json", "r") as f:
        fc = json.load(f)
        if isinstance(fc, dict):
            fc = fc.get("feature_columns", fc.get("features"))

    le = joblib.load(MODEL_DIR / "ea_ids_label_encoder.joblib")
    clean["Label"] = clean["Label"].str.strip()
    y_all = le.transform(clean["Label"])

    X_all = clean[fc].copy()
    for col in X_all.columns:
        X_all[col] = pd.to_numeric(X_all[col], errors="coerce")
    X_all = X_all.replace([np.inf, -np.inf], np.nan)

    idx_val = np.load(EVAL_DIR / "reconstructed_val_indices.npy")
    idx_test = np.load(EVAL_DIR / "reconstructed_test_indices.npy")

    return X_all, y_all, idx_val, idx_test, fc, le


def evaluate_predictions(y_true, y_pred, le):
    """Compute overall accuracy, macro, and weighted metrics."""
    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": w_p,
        "weighted_recall": w_r,
        "weighted_f1": w_f1,
    }


def compute_per_class_metrics(y_true, y_pred, le):
    """Compute precision, recall, f1, support per class."""
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(le.classes_)), zero_division=0
    )
    df = pd.DataFrame({
        "class": le.classes_,
        "support": s,
        "precision": p,
        "recall": r,
        "f1": f1,
    })
    return df


def tune_cascade_threshold(dt, rf, X_val_imp, y_val, thresholds=[1, 3, 5, 7, 10, 15, 20, 25, 50]):
    """Tune cascade leaf support threshold exclusively on validation data."""
    print("\n--- Tuning Cascade Threshold on Validation Split ---")
    tree_pred = dt.predict(X_val_imp)
    leaf_ids = dt.apply(X_val_imp)
    leaf_support = dt.tree_.n_node_samples[leaf_ids]

    records = []
    best_t = 10
    best_macro_f1 = -1.0

    for t in thresholds:
        pred = tree_pred.copy()
        routed = leaf_support <= t
        pct_routed = (routed.sum() / len(y_val)) * 100.0

        if routed.any():
            pred[routed] = rf.predict(X_val_imp[routed])

        acc = accuracy_score(y_val, pred)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_val, pred, average="macro", zero_division=0
        )
        w_p, w_r, w_f1, _ = precision_recall_fscore_support(
            y_val, pred, average="weighted", zero_division=0
        )

        record = {
            "threshold": t,
            "val_samples": len(y_val),
            "pct_routed_to_rf": pct_routed,
            "val_accuracy": acc,
            "val_macro_precision": macro_p,
            "val_macro_recall": macro_r,
            "val_macro_f1": macro_f1,
            "val_weighted_f1": w_f1,
        }
        records.append(record)
        print(f"Threshold T={t:2d} | Routed: {pct_routed:6.2f}% | Val Acc: {acc:.6f} | Val Macro-F1: {macro_f1:.6f}")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_t = t

    tuning_df = pd.DataFrame(records)
    tuning_df.to_csv(EVAL_DIR / "cascade_validation_tuning.csv", index=False)
    print(f"Optimal validation threshold: T={best_t} (Val Macro-F1: {best_macro_f1:.6f})")
    return best_t, tuning_df


def benchmark_model_timing(model_func, X_test_prep, batch_sizes=[1, 1000, 10000], repetitions=5):
    """
    Measure first-call vs warmed-up inference latency and throughput.
    Reports separate first call and average +- std of warmed-up runs.
    """
    timing_results = {}

    for b in batch_sizes:
        if b > len(X_test_prep):
            continue
        X_sample = X_test_prep[:b]

        # First call (cold run)
        t0 = time.perf_counter()
        _ = model_func(X_sample)
        cold_sec = time.perf_counter() - t0
        cold_per_flow_ms = (cold_sec / b) * 1000.0

        # Warmed-up repetitions
        warm_times = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            _ = model_func(X_sample)
            t_elapsed = time.perf_counter() - t0
            warm_times.append(t_elapsed)

        mean_sec = np.mean(warm_times)
        std_sec = np.std(warm_times)
        mean_per_flow_ms = (mean_sec / b) * 1000.0
        std_per_flow_ms = (std_sec / b) * 1000.0
        throughput = b / mean_sec if mean_sec > 0 else 0.0

        timing_results[f"b{b}"] = {
            "batch_size": b,
            "cold_seconds": cold_sec,
            "cold_per_flow_ms": cold_per_flow_ms,
            "warm_mean_seconds": mean_sec,
            "warm_std_seconds": std_sec,
            "warm_mean_per_flow_ms": mean_per_flow_ms,
            "warm_std_per_flow_ms": std_per_flow_ms,
            "throughput_flows_sec": throughput,
        }

    return timing_results


def main():
    print("=" * 70)
    print("STARTING EA-IDS 5-MODEL BENCHMARK EVALUATION")
    print("=" * 70)

    # 1. Load data
    print("Loading reconstructed dataset and indices...")
    X_all, y_all, idx_val, idx_test, fc, le = load_dataset_and_indices()
    imputer = joblib.load(MODEL_DIR / "ea_ids_median_imputer.joblib")
    scaler = joblib.load(MODEL_DIR / "ea_ids_standard_scaler.joblib")

    X_val = X_all.iloc[idx_val]
    y_val = y_all[idx_val]
    X_test = X_all.iloc[idx_test]
    y_test = y_all[idx_test]

    print(f"Validation set: {len(y_val)} flows | Test set: {len(y_test)} flows")

    # Preprocessing timing
    t_prep_start = time.perf_counter()
    X_val_imp = imputer.transform(X_val)
    X_test_imp = imputer.transform(X_test)
    prep_tree_time = time.perf_counter() - t_prep_start

    t_scale_start = time.perf_counter()
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    prep_dnn_time = prep_tree_time + (time.perf_counter() - t_scale_start)

    # 2. Model Loading
    print("\nLoading models and measuring load times...")
    t0 = time.perf_counter()
    dt = joblib.load(MODEL_DIR / "decision_tree_baseline.joblib")
    dt_load_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    rf_path = MODEL_DIR / "random_forest_baseline.joblib"
    if not rf_path.exists():
        rf_path = TRANSFER_MODEL_DIR / "random_forest_baseline.joblib"
    rf = joblib.load(rf_path)
    rf_load_time = time.perf_counter() - t0

    # Warm framework import separately to isolate pure model deserialization
    t_tf_start = time.perf_counter()
    import tensorflow as tf
    from keras.models import load_model
    tf_framework_init_time = time.perf_counter() - t_tf_start

    t0 = time.perf_counter()
    dnn_base = load_model(MODEL_DIR / "dnn_baseline_best.keras")
    dnn_base_load_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    dnn_weighted = load_model(MODEL_DIR / "dnn_class_weighted_experiment.keras")
    dnn_weighted_load_time = time.perf_counter() - t0

    print(f"TensorFlow framework init:      {tf_framework_init_time:.4f} s")
    print(f"Decision Tree load time:        {dt_load_time:.4f} s")
    print(f"Random Forest load time:        {rf_load_time:.4f} s")
    print(f"DNN Baseline load time:         {dnn_base_load_time:.4f} s (pure deserialization)")
    print(f"DNN Class-Weighted load time:   {dnn_weighted_load_time:.4f} s (pure deserialization)")

    # 3. Validation Threshold Selection for Cascade
    best_threshold, _ = tune_cascade_threshold(dt, rf, X_val_imp, y_val)

    # 4. Define Prediction Functions
    def predict_tree(X):
        return dt.predict(X)

    def predict_rf(X):
        return rf.predict(X)

    def predict_cascade(X):
        tp = dt.predict(X)
        l_ids = dt.apply(X)
        l_supp = dt.tree_.n_node_samples[l_ids]
        res = tp.copy()
        r = l_supp <= best_threshold
        if r.any():
            res[r] = rf.predict(X[r])
        return res

    def predict_dnn_base(X):
        probs = dnn_base.predict(X, batch_size=2048, verbose=0)
        return np.argmax(probs, axis=1)

    def predict_dnn_weighted(X):
        probs = dnn_weighted.predict(X, batch_size=2048, verbose=0)
        return np.argmax(probs, axis=1)

    model_configs = [
        ("Decision Tree", predict_tree, X_test_imp, dt_load_time, prep_tree_time),
        ("Random Forest", predict_rf, X_test_imp, rf_load_time, prep_tree_time),
        (f"DT + RF Cascade (T={best_threshold})", predict_cascade, X_test_imp, dt_load_time + rf_load_time, prep_tree_time),
        ("Original DNN", predict_dnn_base, X_test_scaled, dnn_base_load_time, prep_dnn_time),
        ("Class-Weighted DNN", predict_dnn_weighted, X_test_scaled, dnn_weighted_load_time, prep_dnn_time),
    ]

    all_metrics = []
    per_class_reports = {}
    confusion_matrices = {}

    print("\n" + "=" * 70)
    print("EVALUATING FIVE MODELS ON RECONSTRUCTED HELD-OUT TEST SPLIT (N=314,651)")
    print("=" * 70)

    for name, pred_fn, X_input, load_time, prep_time in model_configs:
        print(f"\nEvaluating: {name}...")

        # Benchmark timing on sample batches
        timing = benchmark_model_timing(pred_fn, X_input, batch_sizes=[1, 1000, 10000], repetitions=5)

        # Full test scoring
        t_infer_start = time.perf_counter()
        y_pred = pred_fn(X_input)
        full_infer_time = time.perf_counter() - t_infer_start

        perf = evaluate_predictions(y_test, y_pred, le)
        per_class_df = compute_per_class_metrics(y_test, y_pred, le)
        per_class_reports[name] = per_class_df

        cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(le.classes_)))
        confusion_matrices[name] = cm.tolist()

        full_per_flow_ms = (full_infer_time / len(y_test)) * 1000.0
        full_throughput = len(y_test) / full_infer_time

        metric_row = {
            "model": name,
            "test_samples": len(y_test),
            "accuracy": perf["accuracy"],
            "macro_precision": perf["macro_precision"],
            "macro_recall": perf["macro_recall"],
            "macro_f1": perf["macro_f1"],
            "weighted_precision": perf["weighted_precision"],
            "weighted_recall": perf["weighted_recall"],
            "weighted_f1": perf["weighted_f1"],
            "model_load_seconds": load_time,
            "preprocessing_seconds": prep_time,
            "full_test_inference_seconds": full_infer_time,
            "full_test_per_flow_ms": full_per_flow_ms,
            "full_test_throughput_flows_sec": full_throughput,
            "single_flow_cold_latency_ms": timing["b1"]["cold_per_flow_ms"],
            "single_flow_warm_latency_ms": timing["b1"]["warm_mean_per_flow_ms"],
            "single_flow_warm_std_ms": timing["b1"]["warm_std_per_flow_ms"],
            "b1000_throughput_flows_sec": timing["b1000"]["throughput_flows_sec"],
            "b10000_throughput_flows_sec": timing.get("b10000", {}).get("throughput_flows_sec", 0.0),
        }
        all_metrics.append(metric_row)

        print(f"  Accuracy:      {perf['accuracy']:.6f}")
        print(f"  Macro-F1:      {perf['macro_f1']:.6f}")
        print(f"  Weighted-F1:   {perf['weighted_f1']:.6f}")
        print(f"  Full Test Inf: {full_infer_time:.2f} s ({full_throughput:.1f} flows/s, {full_per_flow_ms:.4f} ms/flow)")
        print(f"  Single-flow:   cold={timing['b1']['cold_per_flow_ms']:.3f} ms, warm={timing['b1']['warm_mean_per_flow_ms']:.3f} +- {timing['b1']['warm_std_per_flow_ms']:.3f} ms")

    # 5. Persist Evaluation Results
    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = EVAL_DIR / "ea_ids_five_model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Combined per-class comparison table
    combined_per_class = pd.DataFrame({"class": le.classes_, "support": per_class_reports["Decision Tree"]["support"]})
    for name in [m[0] for m in model_configs]:
        df_p = per_class_reports[name]
        combined_per_class[f"{name}_precision"] = df_p["precision"]
        combined_per_class[f"{name}_recall"] = df_p["recall"]
        combined_per_class[f"{name}_f1"] = df_p["f1"]

    combined_per_class.to_csv(EVAL_DIR / "ea_ids_per_class_comparison.csv", index=False)

    # Confusion matrices
    with open(EVAL_DIR / "ea_ids_confusion_matrices.json", "w") as f:
        json.dump(confusion_matrices, f)

    print("\n" + "=" * 70)
    print(f"ALL EVALUATIONS COMPLETE. Artifacts saved to: {EVAL_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
