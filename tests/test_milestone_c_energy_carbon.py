"""
tests/test_milestone_c_energy_carbon.py
Focused test suite for Milestone C: Reproducible Energy and Carbon Evaluation.
"""

import json
from pathlib import Path
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "captures" / "evaluation"
MODEL_DIR = PROJECT_ROOT / "models" / "ea_ids"


class TestBenchmarkArtifactsExistence:
    """Verify that all Milestone C artifacts exist under captures/evaluation/ and are valid."""

    def test_benchmark_script_exists(self):
        script_path = EVAL_DIR / "benchmark_energy_carbon.py"
        assert script_path.exists(), f"Benchmark script missing: {script_path}"
        assert script_path.stat().st_size > 1000

    def test_benchmark_test_data_10k_structure(self):
        test_csv = EVAL_DIR / "benchmark_test_data_10k.csv"
        assert test_csv.exists(), f"10k test dataset missing: {test_csv}"
        df = pd.read_csv(test_csv)
        assert len(df) == 10000, f"Expected 10,000 rows, found {len(df)}"

        with open(MODEL_DIR / "feature_columns.json", "r") as f:
            fc = json.load(f)
            if isinstance(fc, dict):
                fc = fc.get("feature_columns", fc.get("features"))
        assert len(fc) == 79

        # Ensure all 79 canonical features are present
        for col in fc:
            assert col in df.columns, f"Missing canonical feature: {col}"
        assert "Label" in df.columns, "Missing ground truth Label column"

    def test_raw_measurements_json_validity(self):
        raw_path = EVAL_DIR / "energy_carbon_benchmark_raw.json"
        assert raw_path.exists(), f"Raw benchmark measurements missing: {raw_path}"
        with open(raw_path, "r") as f:
            data = json.load(f)

        assert "environment" in data
        assert "benchmark_protocol" in data
        assert "raw_measurements" in data
        assert len(data["raw_measurements"]) >= 150  # 35 runs per model * 5 models = 175 runs

        protocol = data["benchmark_protocol"]
        assert protocol["canonical_feature_count"] == 79
        assert protocol["cascade_threshold"] == 3
        assert protocol["batch_sizes"] == [1, 100, 1000, 10000]

    def test_summary_csv_validity(self):
        summary_path = EVAL_DIR / "energy_carbon_benchmark_summary.csv"
        assert summary_path.exists(), f"Summary benchmark CSV missing: {summary_path}"
        df = pd.read_csv(summary_path)

        expected_models = [
            "Decision Tree",
            "Random Forest",
            "DT + RF Cascade (T=3)",
            "Original DNN",
            "Class-Weighted DNN",
        ]
        assert set(df["model"].unique()) == set(expected_models)
        assert set(df["batch_size"].unique()) == {1, 100, 1000, 10000}
        assert len(df) == 20  # 5 models * 4 batch sizes

    def test_methodology_report_validity(self):
        report_path = EVAL_DIR / "methodology_report.md"
        assert report_path.exists(), f"Methodology report missing: {report_path}"
        content = report_path.read_text(encoding="utf-8")
        assert "# GreenCyber Milestone C" in content
        assert "Energy and Carbon Integrity Analysis" in content
        assert "AMD" in content or "Windows" in content
        assert "UNAVAILABLE" in content


class TestEnergyAndCarbonIntegrity:
    """Verify integrity rules: no fake measured energy, clear proxy separation, valid stats."""

    @pytest.fixture(autouse=True)
    def load_summary(self):
        self.summary_df = pd.read_csv(EVAL_DIR / "energy_carbon_benchmark_summary.csv")

    def test_measured_energy_is_strictly_unavailable(self):
        assert (self.summary_df["energy_measured_status"] == "UNAVAILABLE").all(), (
            "Integrity violation: energy_measured_status must be UNAVAILABLE when physical counters are absent."
        )

    def test_energy_measurement_source_documents_limitation(self):
        for source in self.summary_df["energy_measurement_source"]:
            assert "No physical hardware energy counter" in source

    def test_non_negative_metrics(self):
        assert (self.summary_df["infer_latency_mean_ms"] > 0).all()
        assert (self.summary_df["inference_throughput_flows_sec"] > 0).all()
        assert (self.summary_df["end_to_end_throughput_flows_sec"] > 0).all()
        assert (self.summary_df["cpu_utilization_mean_pct"] >= 0).all()
        assert (self.summary_df["process_working_set_peak_mb"] > 0).all()

    def test_tree_is_faster_than_random_forest(self):
        for b in [1, 100, 1000, 10000]:
            dt_lat = self.summary_df[(self.summary_df["model"] == "Decision Tree") & (self.summary_df["batch_size"] == b)]["infer_latency_mean_ms"].iloc[0]
            rf_lat = self.summary_df[(self.summary_df["model"] == "Random Forest") & (self.summary_df["batch_size"] == b)]["infer_latency_mean_ms"].iloc[0]
            assert dt_lat < rf_lat, f"Decision Tree latency ({dt_lat} ms) must be faster than RF ({rf_lat} ms) at batch {b}"

    def test_dnn_requires_scaling_overhead(self):
        for b in [1, 100, 1000, 10000]:
            tree_prep = self.summary_df[(self.summary_df["model"] == "Decision Tree") & (self.summary_df["batch_size"] == b)]["preprocessing_seconds"].iloc[0]
            dnn_prep = self.summary_df[(self.summary_df["model"] == "Original DNN") & (self.summary_df["batch_size"] == b)]["preprocessing_seconds"].iloc[0]
            assert dnn_prep > tree_prep, f"DNN preprocessing ({dnn_prep}s) must include scaling overhead vs Tree ({tree_prep}s) at batch {b}"

    def test_estimated_proxy_values_are_distinct_and_positive(self):
        assert (self.summary_df["estimated_energy_tdp_proxy_mj"] > 0).all()
        assert (self.summary_df["estimated_energy_proxy_uj_per_flow"] > 0).all()
        assert (self.summary_df["estimated_carbon_proxy_ug_co2e_per_flow"] > 0).all()
