"""
tests/test_visible_live_analysis_ui.py
======================================
Comprehensive Test Suite for GreenCyber Section 7:
Mandatory Visible Live-Analysis UI Requirements.

Verifies:
A. Live Packet Feed:
   - Continuously refreshed newest-first table of captured packet metadata.
   - Required fields: timestamp, src_ip, dst_ip, src_port, dst_port, protocol, length_bytes, tcp_flags, flow_id.
   - Packet count captured vs displayed.
   - Bounded memory buffer (deque maxlen=250), zero packet payload exposure.
B. Five-Model Per-Flow Comparison:
   - Visible table with one row per eligible completed flow when comparison mode is enabled.
   - Columns: Flow ID, timestamp, Decision Tree, Random Forest, Cascade, Original DNN, Class-Weighted DNN, Agreement, Cycle ID.
   - Same eligible batch, canonical preprocessing (unscaled for trees, scaled for DNNs).
   - Explicit error status if model fails / incomplete cycle.
C. Primary Detector Results:
   - Always displayed even when comparison mode disabled.
   - Includes Flow ID, timestamp, model name, predicted class, inference latency, confidence/support.
D. Complete 79-Feature Inspection:
   - For each completed flow, exactly 79 canonical features in exact order from feature_columns.json.
   - Schema validation before inference.
   - Clear distinction between raw extracted value, imputed input (trees), and scaled input (DNNs).
E. Visible Cycle and Resource Comparison:
   - Cycle history table: start/end time, batch size, duration, lag, status, processed-flow count.
   - Five-model resource measurements + energy/carbon proxy estimates.
   - Mandatory statement that physical energy measurement is UNAVAILABLE.
   - Primary-only measurements distinguished from five-model comparison measurements.
F. Live Refresh & Layout:
   - Streamlit layout includes all 6 required tabs/sections.
G. Final Acceptance & Session Reset:
   - Clean shutdown and cleanup resets all visible live data structures.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_capture_manager import (
    CaptureState,
    LiveCaptureManager,
    LiveCaptureSession,
    compute_proxy_energy_carbon,
)
from ea_ids_feature_adapter import load_canonical_feature_names


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def python_flow():
    py_flow = PROJECT_ROOT / ".venv-flow" / "Scripts" / "python.exe"
    if not py_flow.exists():
        py_flow = Path(sys.executable)
    return py_flow


@pytest.fixture
def manager(tmp_path):
    mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
    mgr.session = LiveCaptureSession(temp_dir=tmp_path)
    return mgr


@pytest.fixture
def canonical_features():
    return load_canonical_feature_names()


@pytest.fixture
def sample_features_df(canonical_features):
    """Synthetic DataFrame with exactly 79 canonical features for 3 flows."""
    np.random.seed(42)
    data = {col: np.random.uniform(0.0, 100.0, size=3) for col in canonical_features}
    # Introduce one NaN and one Inf to test quality status reporting
    data[canonical_features[2]][0] = np.nan
    data[canonical_features[4]][1] = np.inf
    return pd.DataFrame(data)


@pytest.fixture
def sample_metadata_df():
    """Metadata DataFrame for 3 synthetic flows."""
    return pd.DataFrame([
        {
            "src_ip": "192.168.1.10",
            "dst_ip": "10.0.0.1",
            "src_port": 54321,
            "dst_port": 80,
            "protocol": 6,
            "timestamp": 1729780000.123,
        },
        {
            "src_ip": "192.168.1.11",
            "dst_ip": "10.0.0.2",
            "src_port": 54322,
            "dst_port": 443,
            "protocol": 6,
            "timestamp": 1729780005.456,
        },
        {
            "src_ip": "192.168.1.12",
            "dst_ip": "10.0.0.3",
            "src_port": 54323,
            "dst_port": 53,
            "protocol": 17,
            "timestamp": 1729780010.789,
        },
    ])


# ── Requirement A: Live Packet Feed ──────────────────────────────────────────


class TestLivePacketFeed:
    """Requirement A: Continuously refreshed, newest-first packet feed."""

    def test_continuous_flow_buffer_packet_metadata_structure(self, python_flow):
        """Verify via .venv-flow that ContinuousFlowBuffer extracts required metadata and omits payloads."""
        script = """
import time
from scapy.layers.inet import IP, TCP
from capture_worker import ContinuousFlowBuffer

buf = ContinuousFlowBuffer(max_buffer_flows=100)
assert len(buf.recent_packets) == 0
assert buf.recent_packets.maxlen == 250

pkt = IP(src="192.168.1.50", dst="93.184.216.34") / TCP(sport=49152, dport=443, flags="SA")
pkt.time = 1729781234.567
buf.add_packet(pkt)

assert len(buf.recent_packets) == 1
p = buf.recent_packets[0]
for k in ["timestamp", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "length_bytes", "tcp_flags", "flow_id"]:
    assert k in p, f"Missing {k}"

assert p["src_ip"] == "192.168.1.50"
assert p["dst_ip"] == "93.184.216.34"
assert p["src_port"] == 49152
assert p["dst_port"] == 443
assert p["protocol"] == "TCP"
assert "SYN" in p["tcp_flags"] and "ACK" in p["tcp_flags"]
assert "payload" not in p
print("METADATA_EXTRACT_SUCCESS")
"""
        res = subprocess.run(
            [str(python_flow), "-c", script],
            capture_output=True,
            text=True,
            timeout=20,
            cwd=str(PROJECT_ROOT),
        )
        assert res.returncode == 0, f"Failed: {res.stderr}\n{res.stdout}"
        assert "METADATA_EXTRACT_SUCCESS" in res.stdout

    def test_buffer_memory_is_strictly_bounded(self, python_flow):
        """Verify that packet queue does not exceed max capacity of 250."""
        script = """
import time
from scapy.layers.inet import IP, TCP
from capture_worker import ContinuousFlowBuffer

buf = ContinuousFlowBuffer(max_buffer_flows=100)
for i in range(300):
    pkt = IP(src=f"10.0.0.{i % 250}", dst="1.1.1.1") / TCP(sport=1000 + i, dport=80)
    pkt.time = time.time() + i
    buf.add_packet(pkt)

assert len(buf.recent_packets) == 250
assert buf.total_packets_received == 300
print("BOUNDED_BUFFER_SUCCESS")
"""
        res = subprocess.run(
            [str(python_flow), "-c", script],
            capture_output=True,
            text=True,
            timeout=20,
            cwd=str(PROJECT_ROOT),
        )
        assert res.returncode == 0, f"Failed: {res.stderr}\n{res.stdout}"
        assert "BOUNDED_BUFFER_SUCCESS" in res.stdout

    def test_recent_packets_file_write_and_poll(self, tmp_path):
        """Verify that recent_packets.json is read by poll_continuous_capture into session."""
        sample_pkts = [
            {
                "timestamp": "21:00:01.123",
                "epoch": 1729780001.123,
                "src_ip": "10.0.0.5",
                "dst_ip": "8.8.8.8",
                "src_port": 5353,
                "dst_port": 53,
                "protocol": "UDP",
                "length_bytes": 64,
                "tcp_flags": "-",
                "flow_id": "10.0.0.5:5353 <-> 8.8.8.8:53 (UDP)",
            }
        ]
        pkts_file = tmp_path / "recent_packets.json"
        pkts_file.write_text(json.dumps(sample_pkts), encoding="utf-8")

        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        mgr.session = LiveCaptureSession(temp_dir=tmp_path, is_continuous=True, state=CaptureState.CAPTURING)

        mgr.poll_continuous_capture()
        assert len(mgr.session.recent_packets) == 1
        assert mgr.session.recent_packets[0]["src_ip"] == "10.0.0.5"
        assert mgr.session.recent_packets[0]["dst_ip"] == "8.8.8.8"
        assert mgr.session.recent_packets[0]["protocol"] == "UDP"


# ── Requirement D: Complete 79-Feature Inspection ─────────────────────────────


class TestCanonical79FeatureInspection:
    """Requirement D: Inspection view with all 79 canonical features in exact order."""

    def test_79_features_order_and_distinct_representations(
        self, manager, canonical_features, sample_features_df, sample_metadata_df
    ):
        """Verify that inspected flows contain exactly 79 features in exact order with raw, imputed, and scaled values."""
        assert len(canonical_features) == 79

        meta = {"cycle_id": 1, "timestamp": time.time(), "flows_completed": 3}

        with patch("live_capture_manager.validate_ea_ids_input") as mock_val:
            mock_val.return_value = (sample_features_df, sample_metadata_df, [], [])

            csv_path = manager.session.temp_dir / "cycle_00001_flows.csv"
            sample_features_df.to_csv(csv_path, index=False)
            meta["flows_file"] = "cycle_00001_flows.csv"

            manager._process_continuous_cycle(meta)

        assert len(manager.session.inspected_flows) == 3
        flow_record = manager.session.inspected_flows[0]

        assert flow_record["feature_count"] == 79
        assert flow_record["schema_valid"] is True
        assert len(flow_record["table"]) == 79

        # Check exact order matching feature_columns.json
        table = flow_record["table"]
        for idx, row in enumerate(table):
            assert row["#"] == idx + 1
            assert row["Canonical Feature Name"] == canonical_features[idx]
            assert "Raw Extracted Value" in row
            assert "Imputed Input (Trees)" in row
            assert "Scaled Input (DNNs)" in row
            assert "Data Quality Status" in row

        # Check that NaN feature is flagged as Imputed (Missing)
        nan_row = table[2]
        assert nan_row["Data Quality Status"] == "Imputed (Missing)"
        assert nan_row["Raw Extracted Value"] == "NaN"
        assert not np.isnan(float(nan_row["Imputed Input (Trees)"]))

        # Flow 2 has Inf feature at index 4
        flow2_table = manager.session.inspected_flows[1]["table"]
        inf_row = flow2_table[4]
        assert inf_row["Data Quality Status"] == "Imputed (Non-Finite)"
        assert not np.isinf(float(inf_row["Imputed Input (Trees)"]))


# ── Requirement C: Primary Detector Results ───────────────────────────────────


class TestPrimaryDetectorResults:
    """Requirement C: Primary detector prediction stream with latency and confidence/support."""

    def test_primary_detector_predictions_recorded(
        self, manager, sample_features_df, sample_metadata_df
    ):
        """Verify that primary predictions are recorded with flow ID, timestamp, model, and latency."""
        meta = {"cycle_id": 1, "timestamp": time.time(), "flows_completed": 3}
        csv_path = manager.session.temp_dir / "cycle_00001_flows.csv"
        sample_features_df.to_csv(csv_path, index=False)
        meta["flows_file"] = "cycle_00001_flows.csv"

        with patch("live_capture_manager.validate_ea_ids_input") as mock_val:
            mock_val.return_value = (sample_features_df, sample_metadata_df, [], [])
            manager._process_continuous_cycle(meta)

        assert len(manager.session.primary_predictions_records) == 3
        rec = manager.session.primary_predictions_records[0]

        assert "flow_id" in rec
        assert "timestamp" in rec
        assert "primary_model" in rec
        assert "predicted_class" in rec
        assert "inference_latency_ms" in rec
        assert "confidence_support" in rec
        assert rec["cycle_id"] == 1

        assert rec["flow_id"].startswith("192.168.1.10:54321")
        assert rec["inference_latency_ms"] >= 0.0


# ── Requirement B: Five-Model Per-Flow Comparison ────────────────────────────


class TestFiveModelPerFlowComparison:
    """Requirement B: Per-flow side-by-side comparison across all 5 models."""

    def test_five_model_per_flow_comparison_rows(
        self, manager, sample_features_df, sample_metadata_df
    ):
        """Verify visible table with one row per completed flow and columns for all 5 models."""
        manager.session.comparison_mode = True
        meta = {"cycle_id": 1, "timestamp": time.time(), "flows_completed": 3}
        csv_path = manager.session.temp_dir / "cycle_00001_flows.csv"
        sample_features_df.to_csv(csv_path, index=False)
        meta["flows_file"] = "cycle_00001_flows.csv"

        with patch("live_capture_manager.validate_ea_ids_input") as mock_val:
            mock_val.return_value = (sample_features_df, sample_metadata_df, [], [])
            manager._process_continuous_cycle(meta)

        assert len(manager.session.comparison_flows) == 3
        c_row = manager.session.comparison_flows[0]

        required_cols = [
            "flow_id", "timestamp", "decision_tree", "random_forest",
            "dt_rf_cascade", "original_dnn", "class_weighted_dnn",
            "five_model_agreement", "cycle_id"
        ]
        for col in required_cols:
            assert col in c_row, f"Missing required column '{col}' in comparison_flows"

        assert c_row["cycle_id"] == 1
        assert "ms)" in c_row["decision_tree"]
        assert "ms)" in c_row["random_forest"]
        assert "ms)" in c_row["dt_rf_cascade"]
        assert "ms)" in c_row["original_dnn"]
        assert "ms)" in c_row["class_weighted_dnn"]
        assert "Agreement" in c_row["five_model_agreement"] or "Disagreement" in c_row["five_model_agreement"]

    def test_five_model_handles_model_failure_honestly(
        self, manager, sample_features_df, sample_metadata_df
    ):
        """Verify that when a model fails, it shows explicit ERROR status without fabricating predictions."""
        manager.session.comparison_mode = True
        cycle_record = {"cycle_id": 2, "timestamp": time.time(), "is_complete": True}
        flow_ids = ["Flow_0002_001", "Flow_0002_002", "Flow_0002_003"]
        flow_ts = ["12:00:00", "12:00:01", "12:00:02"]

        # Simulate exception on Original DNN
        with patch.object(LiveCaptureManager, "get_pipeline") as mock_pipe_getter:
            real_pipe = LiveCaptureManager(project_root=PROJECT_ROOT).get_pipeline("cascade", 3)

            def side_effect(mode, threshold=3):
                if mode == "dnn":
                    raise RuntimeError("Simulated Keras CUDA out of memory")
                return real_pipe

            mock_pipe_getter.side_effect = side_effect

            manager._run_five_model_comparison(
                features_df=sample_features_df,
                cycle_record=cycle_record,
                flow_ids=flow_ids,
                flow_timestamps=flow_ts,
            )

        assert cycle_record["is_complete"] is False
        assert "failed in comparison" in cycle_record["error_message"]
        assert len(manager.session.comparison_flows) == 3

        # Check explicit error status
        for row in manager.session.comparison_flows:
            assert "ERROR: Simulated Keras CUDA" in row["original_dnn"]
            assert "INCOMPLETE" in row["five_model_agreement"]


# ── Requirement E: Cycle & Resource Telemetry ────────────────────────────────


class TestCycleAndResourceTelemetry:
    """Requirement E: Cycle history table and physical energy UNAVAILABLE notice."""

    def test_cycle_history_and_physical_energy_unavailable(
        self, manager, sample_features_df, sample_metadata_df
    ):
        """Verify cycle history recording and explicit UNAVAILABLE hardware status."""
        meta = {"cycle_id": 1, "timestamp": time.time(), "flows_completed": 3}
        csv_path = manager.session.temp_dir / "cycle_00001_flows.csv"
        sample_features_df.to_csv(csv_path, index=False)
        meta["flows_file"] = "cycle_00001_flows.csv"

        with patch("live_capture_manager.validate_ea_ids_input") as mock_val:
            mock_val.return_value = (sample_features_df, sample_metadata_df, [], [])
            manager._process_continuous_cycle(meta)

        assert len(manager.session.cycles) == 1
        cycle = manager.session.cycles[0]

        assert cycle["cycle_id"] == 1
        assert cycle["flows_completed"] == 3
        assert cycle["flows_processed"] == 3
        assert cycle["actual_processing_duration"] >= 0.0
        assert "processing_lag" in cycle
        assert "is_delayed" in cycle
        assert cycle["primary_metrics"]["energy_measured_status"] == "UNAVAILABLE"
        assert cycle["primary_metrics"]["modeled_energy_uj_per_flow"] > 0.0
        assert cycle["primary_metrics"]["modeled_carbon_ug_per_flow"] > 0.0


# ── Requirement F: App Layout & Streamlit Verification ────────────────────────


class TestStreamlitUILayoutTabs:
    """Requirement F: Verify that app.py defines all 6 mandatory tabs and renders cleanly."""

    def test_all_six_tabs_defined_in_app_source(self):
        """Verify that app.py defines the exact 6 required tabs."""
        app_path = PROJECT_ROOT / "app.py"
        source = app_path.read_text(encoding="utf-8")

        required_tabs = [
            "📊 1. Capture Status",
            "📡 2. Live Packet Feed",
            "🔬 3. Flow Features (79)",
            "🎯 4. Live Predictions",
            "⚡ 5. Five-Model Comparison",
            "🌱 6. Energy & Resource Telemetry",
        ]
        for tab_label in required_tabs:
            assert tab_label in source, f"Required tab '{tab_label}' missing in app.py"

    def test_streamlit_app_test_renders_live_monitoring_page(self):
        """Verify that Streamlit AppTest can initialize and render the Live Monitoring page."""
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            pytest.skip("streamlit.testing.v1 not available")

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        assert not at.exception, f"AppTest raised exception on run: {at.exception}"

        sidebar_radio = at.sidebar.radio[0]
        assert "📡 Live Monitoring (Prototype)" in sidebar_radio.options
        sidebar_radio.set_value("📡 Live Monitoring (Prototype)").run()

        assert not at.exception, f"AppTest crashed on Live Monitoring page: {at.exception}"

        # Verify page content includes 6 tabs
        tab_labels = [t.label for t in at.tabs]
        assert any("Capture Status" in label for label in tab_labels)
        assert any("Live Packet Feed" in label for label in tab_labels)
        assert any("Flow Features" in label for label in tab_labels)
        assert any("Live Predictions" in label for label in tab_labels)
        assert any("Five-Model Comparison" in label for label in tab_labels)
        assert any("Energy & Resource Telemetry" in label for label in tab_labels)


# ── Requirement G: Session Reset & Cleanup ────────────────────────────────────


class TestSessionResetAndCleanup:
    """Requirement G: Session cleanup cleans state and resets all visible structures."""

    def test_cleanup_resets_all_visible_data_structures(self, manager):
        """Verify that calling cleanup resets recent_packets, inspected_flows, comparison_flows, etc."""
        manager.session.recent_packets = [{"timestamp": "12:00:00"}]
        manager.session.inspected_flows = [{"flow_id": "flow1"}]
        manager.session.comparison_flows = [{"flow_id": "flow1"}]
        manager.session.comparison_flows_df = pd.DataFrame([{"flow_id": "flow1"}])
        manager.session.primary_predictions_records = [{"flow_id": "flow1"}]

        manager.cleanup()

        assert manager.session.state == CaptureState.INACTIVE
        assert len(manager.session.recent_packets) == 0
        assert len(manager.session.inspected_flows) == 0
        assert len(manager.session.comparison_flows) == 0
        assert manager.session.comparison_flows_df is None
        assert len(manager.session.primary_predictions_records) == 0
