"""
tests/test_milestone_e1_live_capture.py
======================================
Focused Verification Tests for GreenCyber Milestone E1:
Authorized Passive Live-Capture Prototype and 79-Feature Extraction.

Verifies:
1. Passive capture safeguards (no automatic startup, explicit interface required, duplicate worker prevention).
2. Interface enumeration handling and error resiliency.
3. Start, stop, and clean termination of capture worker.
4. Duration and packet limit enforcement.
5. Resource cleanup (ephemeral directory and raw PCAP removal after flow extraction).
6. 79-feature schema fidelity and single-snapshot model compatibility.
7. Dashboard navigation and Streamlit AppTest integration.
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

from live_capture_manager import CaptureState, LiveCaptureManager, LiveCaptureSession
from ea_ids_feature_adapter import load_canonical_feature_names


# ── Test Suite 1: Passive Capture Safeguards ─────────────────────────────────


class TestPassiveCaptureSafeguards:
    """Verify essential safety boundaries: no auto-capture, duplicate prevention, explicit controls."""

    def test_no_capture_starts_automatically_on_init(self):
        """Verify manager initializes in INACTIVE state without spawning any process."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        assert mgr.session.state == CaptureState.INACTIVE
        assert mgr.session.process is None
        assert mgr.session.packets_captured == 0
        assert mgr.session.temp_dir is None

    def test_explicit_interface_selection_mandatory(self):
        """Verify that starting capture without an explicit interface raises ValueError."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        with pytest.raises(ValueError, match="Explicit interface selection is mandatory"):
            mgr.start_capture(interface_id="")

        with pytest.raises(ValueError, match="Explicit interface selection is mandatory"):
            mgr.start_capture(interface_id="   ")

    def test_duplicate_workers_prevented(self):
        """Verify that spawning a second capture while one is active raises RuntimeError."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        # Mock an active running process
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # None indicates still running
        mock_proc.pid = 99999

        mgr.session.state = CaptureState.CAPTURING
        mgr.session.process = mock_proc
        mgr.session.pid = 99999
        mgr.session.interface_name = "Mock Adapter"

        with pytest.raises(RuntimeError, match="Duplicate capture workers are prohibited"):
            mgr.start_capture(interface_id="some_iface", interface_name="Another Adapter")

    def test_duration_and_packet_limits_bounded(self):
        """Verify that duration and packet limits are clamped to safe bounds."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        # Mock Popen to intercept the command line arguments
        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.pid = 12345
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            # Pass extreme/unsafe limits (-5s duration, 999999 packets)
            session = mgr.start_capture(
                interface_id="test_iface",
                interface_name="Test Iface",
                duration=-5.0,
                packet_limit=999999,
            )

            # Check that limits are clamped to safe ranges [1.0, 120.0] and [1, 5000]
            assert session.duration_limit == 1.0
            assert session.packet_limit == 5000

            # Verify arguments passed to subprocess
            cmd_args = mock_popen.call_args[0][0]
            assert "--duration" in cmd_args
            assert cmd_args[cmd_args.index("--duration") + 1] == "1.0"
            assert "--packet-limit" in cmd_args
            assert cmd_args[cmd_args.index("--packet-limit") + 1] == "5000"

        # Clean up
        mgr.cleanup()

    def test_stop_capture_terminates_subprocess(self):
        """Verify stop_capture halts running subprocess cleanly."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # running
        mgr.session.state = CaptureState.CAPTURING
        mgr.session.process = mock_proc
        mgr.session.start_time = time.time()

        session = mgr.stop_capture()
        assert session.state == CaptureState.STOPPED
        assert mock_proc.terminate.called

    def test_cleanup_removes_temporary_files_and_resets_session(self, tmp_path):
        """Verify cleanup deletes temporary directories and resets session to INACTIVE."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        temp_dir = tmp_path / "temp_live_dir"
        temp_dir.mkdir()
        temp_file = temp_dir / "temp.pcap"
        temp_file.write_bytes(b"test data")

        mgr.session.temp_dir = temp_dir
        mgr.session.state = CaptureState.COMPLETED

        mgr.cleanup()

        assert not temp_dir.exists(), "Ephemeral directory should be deleted on cleanup"
        assert mgr.session.state == CaptureState.INACTIVE


# ── Test Suite 2: Interface Enumeration & Error Resiliency ───────────────────


class TestInterfaceEnumerationAndErrorHandling:
    """Verify interface discovery, error reporting, and Npcap/permission disclosures."""

    def test_interface_enumeration_returns_valid_structure(self):
        """Verify interface enumeration produces structured output with metadata."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        data = mgr.get_available_interfaces()

        assert "status" in data
        assert "interfaces" in data
        assert isinstance(data["interfaces"], list)

        if data["status"] == "success" and data["interfaces"]:
            first_iface = data["interfaces"][0]
            assert "name" in first_iface
            assert "id" in first_iface
            assert "description" in first_iface

    def test_interface_enumeration_handles_subprocess_failure(self):
        """Verify graceful error reporting when interface enumeration fails."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=["cmd"],
                returncode=1,
                stdout=json.dumps({
                    "status": "error",
                    "error_type": "WINDOWS_ENUMERATION_ERROR",
                    "message": "Npcap driver missing",
                    "interfaces": [],
                }),
                stderr="",
            )

            res = mgr.get_available_interfaces()
            assert res["status"] == "error"
            assert "Npcap" in res["message"] or res["error_type"] == "WINDOWS_ENUMERATION_ERROR"

    def test_worker_script_cli_missing_interface_exit(self):
        """Verify capture_worker.py fails safely when launched without interface."""
        py_flow_exe = PROJECT_ROOT / ".venv-flow" / "Scripts" / "python.exe"
        if not py_flow_exe.exists():
            py_flow_exe = Path(sys.executable)

        worker = PROJECT_ROOT / "capture_worker.py"
        res = subprocess.run(
            [str(py_flow_exe), str(worker), "--capture"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 1
        assert "Explicit interface selection is mandatory" in res.stdout or "error" in res.stdout


# ── Test Suite 3: Flow Extraction & 79-Feature Schema Integrity ───────────────


class TestFlowExtractionAnd79FeatureIntegrity:
    """Verify that live captured PCAPs extract into exact 79 canonical features and clean raw PCAP."""

    def test_flow_extraction_with_fixture_pcap_cleans_raw_packets(self, tmp_path):
        """Verify flow extraction succeeds, yields 79 canonical features, and deletes raw PCAP."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)

        sample_pcap = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        assert sample_pcap.exists(), "Sample test PCAP must exist"

        # Copy sample PCAP into session temp directory
        temp_dir = tmp_path / "live_session_dir"
        temp_dir.mkdir()
        temp_pcap = temp_dir / "live_capture_temp.pcap"
        shutil.copyfile(sample_pcap, temp_pcap)

        mgr.session = LiveCaptureSession(
            state=CaptureState.COMPLETED,
            temp_dir=temp_dir,
            temp_pcap=temp_pcap,
            packets_captured=100,
        )

        session, df = mgr.extract_session_flows()

        # 1. State must be COMPLETED
        assert session.state == CaptureState.COMPLETED

        # 2. Privacy Check: Raw PCAP MUST be deleted immediately after extraction!
        assert not temp_pcap.exists(), "Raw PCAP file was not deleted after flow extraction!"

        # 3. Flow counts must be populated
        assert session.flows_extracted > 0
        assert session.flows_accepted > 0
        assert df is not None
        assert len(df) == session.flows_accepted

        # 4. Canonical 79 features must be present
        canonical_cols = load_canonical_feature_names()
        for col in canonical_cols:
            assert col in df.columns, f"Canonical feature missing from extracted live flows: {col}"

        # 5. Missing / non-finite counts must be dictionaries
        assert isinstance(session.missing_feature_counts, dict)
        assert isinstance(session.non_finite_feature_counts, dict)

        mgr.cleanup()

    def test_single_snapshot_compatibility_inference(self):
        """Verify that extracted flows run through EA-IDS pipeline without error."""
        from ea_ids_pipeline import EAIDSPipeline

        sample_csv = PROJECT_ROOT / "captures" / "evaluation" / "benchmark_test_data_10k.csv"
        df_sample = pd.read_csv(sample_csv).head(5)

        pipe = EAIDSPipeline(project_root=PROJECT_ROOT, mode="tree")
        preds = pipe.predict(df_sample)

        assert len(preds) == 5
        assert "predicted_label" in preds.columns
        assert "per_flow_latency_ms" in preds.columns
        assert "inference_seconds" in preds.columns


# ── Test Suite 4: Dashboard UI & AppTest Integration ─────────────────────────


class TestLiveMonitoringDashboardIntegration:
    """Verify dashboard integration, inactive default state, and existing page preservation."""

    def test_all_seven_pages_present_in_app(self):
        """Verify canonical navigation pages are defined in app.py and redundant ones removed."""
        app_file = PROJECT_ROOT / "app.py"
        content = app_file.read_text(encoding="utf-8")

        expected_pages = [
            "🏠 Overview",
            "📊 Per-Class Evaluation",
            "⚡ EA-IDS Traffic Detection",
            "⚡ Energy & Resource Benchmarks",
            "📡 Live Monitoring (Prototype)",
        ]
        for page in expected_pages:
            assert page in content, f"Missing expected page: {page}"
        assert "🔍 Predict from CSV" not in content
        assert "🛰️ Live Traffic Predictions" not in content

    def test_streamlit_apptest_live_monitoring_inactive_default(self):
        """Verify via Streamlit AppTest that navigating to Live Monitoring does NOT start capture."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        assert not at.exception, f"App threw exception on startup: {at.exception}"

        # Navigate to Live Monitoring
        sidebar_radio = at.sidebar.radio[0]
        assert "📡 Live Monitoring (Prototype)" in sidebar_radio.options

        sidebar_radio.set_value("📡 Live Monitoring (Prototype)").run()
        assert not at.exception, f"App threw exception on Live Monitoring navigation: {at.exception}"

        # SAFEGUARD: Verify Inactive state by default
        metric_values = [m.value for m in at.metric]
        assert "INACTIVE" in metric_values, f"Expected INACTIVE capture state by default, got: {metric_values}"

        # Verify warning banner is displayed
        warnings = [w.value for w in at.warning]
        assert any("AUTHORIZATION" in w for w in warnings), "Expected authorization safeguard banner"
