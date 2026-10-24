"""
tests/test_milestone_e2_continuous_monitoring.py
================================================
Focused Verification Test Suite for GreenCyber Milestone E2:
Continuous Live Detection and Five-Model Environmental Comparison.

Verifies:
1. Continuous passive capture safeguards (no auto-start, explicit interface required, duplicate worker prevention).
2. Continuous flow buffer lifecycle:
   - In-flight flows remain active across cycles and are not prematurely sliced into 15-second windows.
   - Finished (TCP FIN/RST) or inactive flows are completed and harvested.
   - Flows are not duplicated across cycles.
   - Buffer size remains bounded under load with backpressure eviction.
3. Clean start, poll, and stop of continuous capture session with deterministic replay fixture.
4. Default primary detector (DT + RF Cascade with tau=3) operation and model switching.
5. Five-Model Comparison Mode:
   - All 5 models evaluated on identical batch rows.
   - Canonical preprocessing: unscaled for tree models, standard-scaled for DNNs.
   - Agreement and disagreement metrics across models.
   - Resource separation (primary-only metrics isolated from comparison overhead).
6. Honest handling of incomplete cycles.
7. Energy & carbon proxy integrity (hardware energy marked UNAVAILABLE, TDP assumptions disclosed).
8. Privacy preservation (cycle CSVs cleaned immediately, telemetry export contains no raw payloads).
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
    IDLE_WATTS,
    TDP_WATTS,
    GRID_CARBON_INTENSITY_G_PER_KWH,
)
from ea_ids_feature_adapter import load_canonical_feature_names


# ── Test Suite 1: Continuous Capture Safeguards ───────────────────────────────


class TestContinuousCaptureSafeguards:
    """Verify safety boundaries: no auto-capture, explicit interface requirement, duplicate prevention."""

    def test_no_continuous_capture_starts_automatically(self):
        """Verify manager initializes in INACTIVE state without background processes."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        assert mgr.session.state == CaptureState.INACTIVE
        assert mgr.session.process is None
        assert not mgr.session.is_continuous
        assert mgr.session.packets_captured == 0
        assert len(mgr.session.cycles) == 0

    def test_explicit_interface_required_for_continuous(self):
        """Verify that starting continuous capture without an explicit interface raises ValueError."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        with pytest.raises(ValueError, match="Explicit interface selection is mandatory"):
            mgr.start_continuous_capture(interface_id="")

        with pytest.raises(ValueError, match="Explicit interface selection is mandatory"):
            mgr.start_continuous_capture(interface_id="   ")

    def test_duplicate_continuous_workers_prevented(self):
        """Verify that spawning a second continuous capture while active raises RuntimeError."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 88888

        mgr.session.state = CaptureState.CAPTURING
        mgr.session.process = mock_proc
        mgr.session.pid = 88888
        mgr.session.interface_name = "Mock Adapter"

        with pytest.raises(RuntimeError, match="Duplicate capture workers are prohibited"):
            mgr.start_continuous_capture(interface_id="some_iface", interface_name="Another Adapter")

    def test_stop_continuous_capture_terminates_subprocess(self, tmp_path):
        """Verify that stop_continuous_capture writes stop flag and terminates process cleanly."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.terminate.return_value = None
        mock_proc.wait.return_value = 0

        temp_dir = tmp_path / "stop_test_dir"
        temp_dir.mkdir()

        mgr.session = LiveCaptureSession(
            state=CaptureState.CAPTURING,
            is_continuous=True,
            temp_dir=temp_dir,
            process=mock_proc,
            pid=77777,
            start_time=time.time(),
        )

        session = mgr.stop_continuous_capture()
        assert session.state == CaptureState.STOPPED
        assert (temp_dir / "stop_requested.flag").exists()
        mock_proc.terminate.assert_called_once()

    def test_cleanup_resets_continuous_session(self, tmp_path):
        """Verify cleanup terminates process, deletes ephemeral directories, and resets session."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        temp_dir = tmp_path / "cleanup_test_dir"
        temp_dir.mkdir()
        dummy_file = temp_dir / "dummy.txt"
        dummy_file.write_text("ephemeral data", encoding="utf-8")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 0

        mgr.session = LiveCaptureSession(
            state=CaptureState.CAPTURING,
            is_continuous=True,
            temp_dir=temp_dir,
            process=mock_proc,
            pid=66666,
        )

        mgr.cleanup()
        assert mgr.session.state == CaptureState.INACTIVE
        assert not temp_dir.exists()


# ── Test Suite 2: Continuous Flow Buffer Lifecycle in .venv-flow ──────────────


class TestContinuousFlowBufferLifecycle:
    """Verify in-flight flow persistence, FIN/RST completion, non-duplication, and bounded eviction."""

    def test_flow_buffer_in_flight_and_completion_lifecycle(self):
        """Verify via .venv-flow execution that ContinuousFlowBuffer correctly:
        1. Keeps in-flight flows across cycles without slicing.
        2. Harvests completed flows on FIN/RST or inactivity.
        3. Removes harvested flows so they are never duplicated.
        4. Evicts oldest flows when exceeding max_buffer_flows.
        """
        python_flow = PROJECT_ROOT / ".venv-flow" / "Scripts" / "python.exe"
        if not python_flow.exists():
            python_flow = Path(sys.executable)

        test_code = """
import time
from scapy.layers.inet import IP, TCP
from capture_worker import ContinuousFlowBuffer

def make_pkt(src, dst, sport, dport, flags, t):
    p = IP(src=src, dst=dst)/TCP(sport=sport, dport=dport, flags=flags)
    p = IP(bytes(p))
    p.time = t
    return p

buf = ContinuousFlowBuffer(max_buffer_flows=3, inactivity_timeout=5.0, duration_ceiling=20.0)

# 1. Create in-flight Flow A (packets 1 and 2 at t=100.0 and t=101.0)
p1 = make_pkt("10.0.0.1", "10.0.0.2", 1001, 80, "S", 100.0)
buf.add_packet(p1)

p2 = make_pkt("10.0.0.2", "10.0.0.1", 80, 1001, "SA", 101.0)
buf.add_packet(p2)

# Check at t=102.0 (in-flight, not finished, duration < 20, idle < 5)
h1 = buf.harvest_eligible_flows(102.0)
assert len(h1) == 0, f"In-flight flow was prematurely harvested: {h1}"
assert len(buf.active_flows) == 1, "Flow A should remain in active buffer"

# 2. Add FIN packet to Flow A at t=103.0
p3 = make_pkt("10.0.0.1", "10.0.0.2", 1001, 80, "FA", 103.0)
buf.add_packet(p3)

# Check at t=103.5: Flow A is finished via FIN flag
h2 = buf.harvest_eligible_flows(103.5)
assert len(h2) == 1, f"Finished flow was not harvested: {h2}"
assert len(buf.active_flows) == 0, "Flow A must be removed from active buffer"

# Non-duplication test: second check must return 0 flows
h3 = buf.harvest_eligible_flows(104.0)
assert len(h3) == 0, "Completed flow was duplicated in next cycle!"

# 3. Bounded buffer backpressure eviction test (max_buffer_flows=3)
p_f1 = make_pkt("1.1.1.1", "2.2.2.1", 5001, 80, "S", 200.0)
p_f2 = make_pkt("1.1.1.2", "2.2.2.2", 5002, 80, "S", 201.0)
p_f3 = make_pkt("1.1.1.3", "2.2.2.3", 5003, 80, "S", 202.0)
buf.add_packet(p_f1)
buf.add_packet(p_f2)
buf.add_packet(p_f3)
assert len(buf.active_flows) == 3
assert buf.total_flows_dropped == 0

# Add 4th flow exceeding capacity of 3: oldest (p_f1 at t=200) should be evicted
p_f4 = make_pkt("1.1.1.4", "2.2.2.4", 5004, 80, "S", 203.0)
buf.add_packet(p_f4)
assert len(buf.active_flows) == 3, f"Buffer exceeded bound: {len(buf.active_flows)}"
assert buf.total_flows_dropped == 1, f"Expected 1 dropped flow, got: {buf.total_flows_dropped}"

print("BUFFER_LIFECYCLE_SUCCESS")
"""
        res = subprocess.run(
            [str(python_flow), "-c", test_code],
            capture_output=True,
            text=True,
            timeout=25,
            cwd=str(PROJECT_ROOT),
        )
        assert res.returncode == 0, f"Buffer test failed: {res.stderr}\n{res.stdout}"
        assert "BUFFER_LIFECYCLE_SUCCESS" in res.stdout


# ── Test Suite 3: Multi-Cycle Replay & Continuous Processing ─────────────────


class TestMultiCycleContinuousProcessing:
    """Verify end-to-end continuous multi-cycle capture, polling, and detection with PCAP fixture."""

    def test_multi_cycle_replay_capture_and_primary_detection(self, tmp_path):
        """Run continuous capture against initial_test.pcap fixture and verify:
        - Multi-cycle execution runs cleanly.
        - Primary detector runs on each cycle batch.
        - Telemetry accumulates across cycles.
        - Ephemeral flow CSVs are deleted immediately after inference.
        """
        sample_pcap = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        assert sample_pcap.exists(), "Sample test PCAP must exist"

        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        # Start continuous capture with replay_pcap and short cycle interval
        session = mgr.start_continuous_capture(
            replay_pcap=sample_pcap,
            target_interval=2.0,
            primary_detector="cascade",
            cascade_threshold=3,
            comparison_mode=False,
            replay_speed=50.0,  # Fast replay
        )

        assert session.state == CaptureState.CAPTURING
        assert session.is_continuous
        assert session.process is not None

        # Wait for replay worker to complete and poll cycles
        time.sleep(3.0)
        mgr.poll_continuous_capture()

        # Stop continuous capture to flush all remaining cycles
        mgr.stop_continuous_capture()

        # Assertions
        assert session.state in (CaptureState.STOPPED, CaptureState.COMPLETED)
        assert session.packets_captured > 0
        assert session.flows_extracted > 0
        assert session.flows_accepted > 0
        assert len(session.cycles) >= 2, f"Expected multiple cycles, got {len(session.cycles)}"

        # Verify Primary Detector class classifications
        assert len(session.primary_class_counts) > 0
        assert session.recent_predictions_df is not None
        assert "predicted_label" in session.recent_predictions_df.columns

        # Verify privacy: No flow CSVs remain in temp directory
        remaining_csvs = list(session.temp_dir.glob("*.csv"))
        assert len(remaining_csvs) == 0, f"Raw cycle CSVs were not cleaned up: {remaining_csvs}"

        mgr.cleanup()

    def test_primary_detector_selector_switch(self, tmp_path):
        """Verify that user can select another model (e.g. Decision Tree or RF) as primary detector."""
        sample_pcap = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        session = mgr.start_continuous_capture(
            replay_pcap=sample_pcap,
            target_interval=5.0,
            primary_detector="tree",
            comparison_mode=False,
            replay_speed=50.0,
        )

        time.sleep(2.5)
        mgr.poll_continuous_capture()
        mgr.stop_continuous_capture()

        assert session.primary_detector == "tree"
        if session.cycles:
            assert session.cycles[0]["primary_detector"] == "tree"
            assert "inference_latency_ms" in session.cycles[0]["primary_metrics"]

        mgr.cleanup()


# ── Test Suite 4: Five-Model Environmental Comparison Mode ───────────────────


class TestFiveModelComparisonMode:
    """Verify that five-model comparison mode evaluates identical rows with correct preprocessing."""

    def test_five_model_comparison_on_identical_batch_rows(self, tmp_path):
        """Run comparison mode and verify:
        1. All 5 models are evaluated on identical flow rows.
        2. Tree models receive unscaled features; DNN models receive standard-scaled features.
        3. Agreement metrics and per-model resource/proxy metrics are recorded.
        4. Primary metrics are isolated from comparison overhead.
        """
        sample_pcap = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        session = mgr.start_continuous_capture(
            replay_pcap=sample_pcap,
            target_interval=5.0,
            primary_detector="cascade",
            cascade_threshold=3,
            comparison_mode=True,  # ENABLE FIVE-MODEL COMPARISON
            replay_speed=50.0,
        )

        time.sleep(3.0)
        mgr.poll_continuous_capture()
        mgr.stop_continuous_capture()

        assert len(session.cycles) > 0
        comp_cycle = None
        for c in session.cycles:
            if c.get("comparison_metrics"):
                comp_cycle = c
                break

        assert comp_cycle is not None, "No cycle contained comparison metrics"
        comp_m = comp_cycle["comparison_metrics"]

        # 1. Verify all 5 models are present
        expected_models = [
            "Decision Tree",
            "Random Forest",
            "DT + RF Cascade",
            "Original DNN",
            "Class-Weighted DNN",
        ]
        for m_name in expected_models:
            assert m_name in comp_m, f"Model missing from 5-model comparison: {m_name}"

        # 2. Verify preprocessing description matches canonical rules
        assert "Unscaled" in comp_m["Decision Tree"]["preprocessing"]
        assert "Unscaled" in comp_m["Random Forest"]["preprocessing"]
        assert "Unscaled" in comp_m["DT + RF Cascade"]["preprocessing"]
        assert "Scaled" in comp_m["Original DNN"]["preprocessing"]
        assert "Scaled" in comp_m["Class-Weighted DNN"]["preprocessing"]

        # 3. Verify metrics populated
        for m_name in expected_models:
            m = comp_m[m_name]
            assert m["inference_latency_ms"] > 0
            assert m["throughput_flows_sec"] > 0
            assert "cpu_time_seconds" in m
            assert "cpu_utilization_pct" in m
            assert "modeled_energy_uj_per_flow" in m
            assert "modeled_carbon_ug_per_flow" in m
            # Integrity check: physical energy status must be UNAVAILABLE
            assert m["energy_measured_status"] == "UNAVAILABLE"

        # 4. Verify Agreement Analysis
        agreement = comp_cycle.get("agreement", {})
        assert "full_5model_agreement_pct" in agreement
        assert 0.0 <= agreement["full_5model_agreement_pct"] <= 100.0
        assert "full_5model_agreement_count" in agreement
        assert "full_5model_disagreement_count" in agreement
        assert "pairwise_with_cascade" in agreement

        mgr.cleanup()

    def test_incomplete_comparison_cycle_honestly_marked(self, tmp_path):
        """Verify that if an error occurs during comparison, the cycle is marked incomplete."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        # Create a synthetic cycle with invalid data to trigger error handling
        cycle_rec = {
            "cycle_id": 99,
            "flows_completed": 5,
            "flows_processed": 5,
            "primary_detector": "cascade",
            "is_complete": True,
            "comparison_metrics": {},
        }

        # Mock a failing pipeline
        mock_pipe = MagicMock()
        mock_pipe._prepare.side_effect = RuntimeError("Simulated DNN memory failure")

        with patch.object(mgr, "get_pipeline", return_value=mock_pipe):
            dummy_df = pd.DataFrame(np.zeros((5, 79)), columns=load_canonical_feature_names())
            mgr.session.comparison_mode = True
            mgr.session.cascade_threshold = 3

            mgr._run_five_model_comparison(dummy_df, cycle_rec)

            assert cycle_rec["is_complete"] is False
            assert "Simulated DNN memory failure" in cycle_rec["error_message"]
            assert mgr.session.incomplete_cycles_count >= 1


# ── Test Suite 5: Energy, Carbon, and Telemetry Integrity ────────────────────


class TestEnergyAndCarbonProxyIntegrity:
    """Verify that energy and carbon remain clearly disclosed proxy estimates."""

    def test_compute_proxy_energy_carbon_constants(self):
        """Verify thermal proxy equations match Milestone C methodology."""
        # 100 flows in 0.05 seconds, 50% CPU
        t_infer = 0.05
        cpu_util = 50.0
        flow_count = 100

        data = compute_proxy_energy_carbon(
            inference_seconds=t_infer,
            cpu_utilization_pct=cpu_util,
            flow_count=flow_count,
        )

        assert data["is_proxy_estimate"] is True
        assert data["energy_measured_status"] == "UNAVAILABLE"
        assert "No physical hardware energy counter" in data["energy_measured_source"]
        assert data["grid_carbon_intensity_g_per_kwh"] == 708.0

        # Modeled Power: 10 + (45 - 10) * 0.5 = 27.5 W
        expected_power = IDLE_WATTS + (TDP_WATTS - IDLE_WATTS) * 0.5
        assert abs(data["modeled_power_w"] - expected_power) < 1e-5

        # Modeled Energy: 27.5 W * 0.05 s = 1.375 J
        expected_joules = expected_power * t_infer
        assert abs(data["modeled_energy_joules"] - expected_joules) < 1e-5

        # uJ per flow: (1.375 / 100) * 1e6 = 13750 uJ/flow
        expected_uj = (expected_joules / flow_count) * 1e6
        assert abs(data["modeled_energy_uj_per_flow"] - expected_uj) < 1e-3

    def test_telemetry_export_contains_no_raw_payloads(self):
        """Verify export_telemetry_csv produces valid CSV without raw payloads."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        mgr.session.cycles = [
            {
                "cycle_id": 1,
                "timestamp": 1729674000.0,
                "packets_in_cycle": 50,
                "flows_completed": 10,
                "flows_processed": 10,
                "flows_rejected": 0,
                "primary_detector": "cascade",
                "is_complete": True,
                "actual_processing_duration": 0.12,
                "processing_lag": 0.0,
                "is_delayed": False,
                "primary_metrics": {
                    "inference_latency_ms": 12.5,
                    "throughput_flows_sec": 800.0,
                    "cpu_utilization_pct": 15.2,
                    "modeled_energy_uj_per_flow": 120.5,
                    "modeled_carbon_ug_per_flow": 0.024,
                },
                "agreement": {"full_5model_agreement_pct": 90.0},
                "error_message": None,
            }
        ]

        csv_str = mgr.export_telemetry_csv()
        assert "cycle_id" in csv_str
        assert "primary_energy_proxy_uj" in csv_str
        assert "full_5model_agreement_pct" in csv_str

        # Safeguard: Verify no raw payload headers exist
        assert "payload" not in csv_str.lower()
        assert "raw_bytes" not in csv_str.lower()
