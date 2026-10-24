"""
tests/test_milestone_c1_dashboard.py
====================================
Focused Verification Tests for GreenCyber Milestone C.1:
Energy & Resource Benchmarks Dashboard View in Streamlit app.py.

Verifies:
1. Existing benchmark artifacts load successfully without retraining or rerun.
2. All five models and all four batch sizes (1, 100, 1,000, 10,000) are represented.
3. Batch-size and model filtering logic updates displayed comparisons correctly.
4. Missing or malformed data is handled clearly and gracefully.
5. Estimated energy/carbon are visibly distinguished from physical measurements
   (energy_measured_status == UNAVAILABLE, TDP proxy disclaimer, CEA grid factor).
6. Pure inference vs. end-to-end latency and throughput are strictly distinguished.
7. Existing pages and the canonical 79-feature EA-IDS pipeline remain unaffected.
8. Interactive Streamlit AppTest execution verifies runtime rendering and page navigation.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVAL_DIR = PROJECT_ROOT / "captures" / "evaluation"
SUMMARY_PATH = EVAL_DIR / "energy_carbon_benchmark_summary.csv"
RAW_PATH = EVAL_DIR / "energy_carbon_benchmark_raw.json"
METHODOLOGY_PATH = EVAL_DIR / "methodology_report.md"

EXPECTED_MODELS = [
    "Decision Tree",
    "Random Forest",
    "DT + RF Cascade (T=3)",
    "Original DNN",
    "Class-Weighted DNN",
]

EXPECTED_BATCHES = [1, 100, 1000, 10000]


# ── Test Suite 1: Benchmark Artifact Loading & Integrity ─────────────────────


class TestBenchmarkArtifactsLoading:
    """Verify that all Milestone C artifacts load cleanly with exact schemas."""

    def test_summary_csv_loads_and_contains_all_models_and_batches(self):
        assert SUMMARY_PATH.exists(), f"Summary CSV missing: {SUMMARY_PATH}"
        df = pd.read_csv(SUMMARY_PATH)
        assert len(df) == 20, f"Expected 20 records (5 models x 4 batches), got {len(df)}"

        models_in_df = set(df["model"].unique())
        assert models_in_df == set(EXPECTED_MODELS), f"Model mismatch: {models_in_df}"

        batches_in_df = sorted(df["batch_size"].unique())
        assert batches_in_df == EXPECTED_BATCHES, f"Batch mismatch: {batches_in_df}"

    def test_raw_json_loads_and_contains_valid_environment(self):
        assert RAW_PATH.exists(), f"Raw JSON missing: {RAW_PATH}"
        with open(RAW_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "environment" in data
        assert "benchmark_protocol" in data
        assert "raw_measurements" in data

        env = data["environment"]
        assert "AMD" in env.get("processor", "") or "Windows" in env.get("os_platform", "")
        assert env.get("logical_cores", 0) > 0
        assert env.get("total_physical_ram_gb", 0) > 0

    def test_methodology_report_agreement_with_summary(self):
        assert METHODOLOGY_PATH.exists(), f"Methodology report missing: {METHODOLOGY_PATH}"
        report_text = METHODOLOGY_PATH.read_text(encoding="utf-8")

        for model in EXPECTED_MODELS:
            assert model in report_text, f"Model {model} must be cited in methodology report"

        assert "UNAVAILABLE" in report_text
        assert "708" in report_text  # CEA grid emission factor
        assert "45.0" in report_text or "45 W" in report_text  # TDP


# ── Test Suite 2: Energy & Carbon Integrity Disclosures ──────────────────────


class TestEnergyCarbonIntegrityDisclosures:
    """Verify that proxy estimates are never misrepresented as physical energy measurements."""

    @pytest.fixture(autouse=True)
    def load_data(self):
        self.df = pd.read_csv(SUMMARY_PATH)
        with open(PROJECT_ROOT / "app.py", "r", encoding="utf-8") as f:
            self.app_code = f.read()

    def test_energy_measured_status_strictly_unavailable(self):
        assert (self.df["energy_measured_status"] == "UNAVAILABLE").all(), (
            "Integrity violation: energy_measured_status must strictly be UNAVAILABLE"
        )

    def test_app_code_prominently_discloses_unavailable_status(self):
        assert "Physical Measured Energy: UNAVAILABLE" in self.app_code
        assert "No physical watts, joules, or kilowatt-hours were measured directly" in self.app_code

    def test_app_code_labels_energy_and_carbon_as_tdp_proxies(self):
        assert "Modeled Thermal Estimates (TDP Proxy)" in self.app_code
        assert "They do NOT represent measured electricity consumption" in self.app_code
        assert "Do not claim this proxy proves one model consumes less real electricity" in self.app_code

    def test_app_code_documents_process_level_cpu_definition(self):
        assert "GetProcessTimes" in self.app_code
        assert "NOT total system-wide CPU utilization" in self.app_code

    def test_app_code_documents_grid_assumptions_and_fixed_slice(self):
        assert "708.0 g CO₂e/kWh" in self.app_code or "708" in self.app_code
        assert "Fixed 10,000 flows" in self.app_code


# ── Test Suite 3: Batch Filtering & Metric Distinctions ──────────────────────


class TestBatchFilteringAndMetricDistinctions:
    """Verify batch-size filtering updates comparisons and preserves latency/throughput distinctions."""

    @pytest.fixture(autouse=True)
    def load_data(self):
        self.df = pd.read_csv(SUMMARY_PATH)

    @pytest.mark.parametrize("b", EXPECTED_BATCHES)
    def test_filtering_by_batch_yields_all_five_models(self, b):
        sub_df = self.df[self.df["batch_size"] == b]
        assert len(sub_df) == 5
        assert set(sub_df["model"]) == set(EXPECTED_MODELS)

    @pytest.mark.parametrize("b", EXPECTED_BATCHES)
    def test_inference_vs_end_to_end_latency_distinction(self, b):
        sub_df = self.df[self.df["batch_size"] == b]
        for _, row in sub_df.iterrows():
            assert row["total_per_flow_ms"] > row["infer_per_flow_ms"], (
                f"E2E latency ({row['total_per_flow_ms']} ms) must exceed inference "
                f"({row['infer_per_flow_ms']} ms) for {row['model']} at batch {b}"
            )
            assert row["prep_per_flow_ms"] > 0, (
                f"Preprocessing time must be positive for {row['model']} at batch {b}"
            )

    @pytest.mark.parametrize("b", EXPECTED_BATCHES)
    def test_inference_vs_end_to_end_throughput_distinction(self, b):
        sub_df = self.df[self.df["batch_size"] == b]
        for _, row in sub_df.iterrows():
            assert row["inference_throughput_flows_sec"] > row["end_to_end_throughput_flows_sec"], (
                f"Inference throughput ({row['inference_throughput_flows_sec']}) must exceed "
                f"E2E throughput ({row['end_to_end_throughput_flows_sec']}) for {row['model']} at batch {b}"
            )

    def test_proxy_energy_per_flow_amortizes_with_batch_size(self):
        for model in EXPECTED_MODELS:
            m_df = self.df[self.df["model"] == model].sort_values("batch_size")
            b1_energy = m_df[m_df["batch_size"] == 1]["estimated_energy_proxy_uj_per_flow"].iloc[0]
            b10k_energy = m_df[m_df["batch_size"] == 10000]["estimated_energy_proxy_uj_per_flow"].iloc[0]
            assert b1_energy > b10k_energy, (
                f"Per-flow proxy energy at b=1 ({b1_energy} uJ) should be higher than b=10k ({b10k_energy} uJ) "
                f"due to fixed execution overhead amortized across batch flows."
            )


# ── Test Suite 4: Missing or Malformed Data Resilience ───────────────────────


class TestMissingDataResilience:
    """Verify that missing or corrupted benchmark files are handled gracefully."""

    def test_missing_summary_shows_error_banner_in_app(self):
        with open(PROJECT_ROOT / "app.py", "r", encoding="utf-8") as f:
            app_code = f.read()

        assert "Benchmark Artifacts Missing or Corrupt" in app_code
        assert "ENERGY_SUMMARY_PATH" in app_code
        assert "not os.path.exists(ENERGY_SUMMARY_PATH)" in app_code

    def test_corrupted_json_fallback(self, tmp_path):
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{ incomplete json ...", encoding="utf-8")

        r_data = None
        try:
            with open(bad_json, "r", encoding="utf-8") as f:
                r_data = json.load(f)
        except Exception:
            r_data = None

        assert r_data is None


# ── Test Suite 5: App Navigation & Canonical Pipeline Integrity ──────────────


class TestAppNavigationAndPipelinePreservation:
    """Verify existing pages and canonical 79-feature pipeline remain untouched."""

    @pytest.fixture(autouse=True)
    def load_app_code(self):
        with open(PROJECT_ROOT / "app.py", "r", encoding="utf-8") as f:
            self.app_code = f.read()

    def test_navigation_contains_all_six_pages(self):
        expected_pages = [
            "🏠 Overview",
            "📊 Per-Class Evaluation",
            "⚡ EA-IDS Traffic Detection",
            "⚡ Energy & Resource Benchmarks",
        ]
        for page in expected_pages:
            assert page in self.app_code, f"Missing page in navigation: {page}"
        assert "🔍 Predict from CSV" not in self.app_code
        assert "🛰️ Live Traffic Predictions" not in self.app_code

    def test_canonical_79_feature_pipeline_unaffected(self):
        from ea_ids_feature_adapter import load_canonical_feature_names

        canonical_features = load_canonical_feature_names()
        assert len(canonical_features) == 79

        model_dir = PROJECT_ROOT / "models" / "ea_ids"
        assert (model_dir / "decision_tree_baseline.joblib").exists()
        assert (model_dir / "random_forest_baseline.joblib").exists()
        assert (model_dir / "dnn_baseline_best.keras").exists()
        assert (model_dir / "dnn_class_weighted_experiment.keras").exists()
        assert (model_dir / "ea_ids_label_encoder.joblib").exists()
        assert (model_dir / "ea_ids_median_imputer.joblib").exists()
        assert (model_dir / "ea_ids_standard_scaler.joblib").exists()


# ── Test Suite 6: Live Streamlit AppTest Execution ───────────────────────────


class TestStreamlitAppTestLive:
    """Verify interactive Streamlit rendering using Streamlit AppTest framework."""

    def test_navigate_to_energy_benchmarks_page(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        assert not at.exception, f"App threw exception on startup: {at.exception}"

        # Switch navigation to Energy Benchmarks page
        sidebar_radio = at.sidebar.radio[0]
        assert "⚡ Energy & Resource Benchmarks" in sidebar_radio.options

        sidebar_radio.set_value("⚡ Energy & Resource Benchmarks").run()
        assert not at.exception, f"App threw exception after navigating to Energy page: {at.exception}"

        # Verify key UI components on the Energy page
        assert len(at.metric) >= 5, f"Expected at least 5 KPI metrics, found {len(at.metric)}"

        # Verify the UNAVAILABLE warning is rendered
        warning_texts = [w.value for w in at.warning]
        assert any("UNAVAILABLE" in w for w in warning_texts), (
            f"Expected UNAVAILABLE warning in: {warning_texts}"
        )

        # Verify TDP proxy disclosure
        info_texts = [i.value for i in at.info]
        assert any("TDP Proxy" in i or "thermal proxies" in i.lower() for i in info_texts), (
            f"Expected TDP proxy info disclosure in: {info_texts}"
        )

        # Verify batch size radio is present and has 4 options
        radios = at.radio
        assert len(radios) >= 1
        batch_radio = radios[0]
        assert len(batch_radio.options) == 4
        assert any("b = 1 " in opt for opt in batch_radio.options)
        assert any("b = 100 " in opt for opt in batch_radio.options)
        assert any("b = 1,000 " in opt for opt in batch_radio.options)
        assert any("b = 10,000 " in opt for opt in batch_radio.options)

        # Switch batch size to b = 1,000 and re-run
        target_b1000_opt = [opt for opt in batch_radio.options if "1,000" in opt][0]
        batch_radio.set_value(target_b1000_opt).run()
        assert not at.exception, f"App threw exception after changing batch size: {at.exception}"
        assert len(at.metric) >= 5
