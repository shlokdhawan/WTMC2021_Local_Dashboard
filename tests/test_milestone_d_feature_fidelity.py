"""
tests/test_milestone_d_feature_fidelity.py
==========================================
Focused Verification Tests for GreenCyber Milestone D:
PCAP Feature Fidelity Audit, Edge-Case Validation, and Prediction Safeguards.

Verifies:
1. Feature-by-feature audit artifact exists and documents all 79 canonical features.
2. The six bulk-flow features are investigated and verified against CICFlowMeter clump semantics.
3. Accurate initial TCP window sizes (fixing the reverse window overwrite defect).
4. Accurate single-interval IAT and active/idle statistical calculations.
5. Robust edge-case handling across TCP, UDP, short/single-packet flows, zero-duration flows,
   empty PCAPs, and malformed PCAPs.
6. Prediction reporting safeguards explicitly distinguish model predictions from ground truth.
7. End-to-end compatibility with the canonical 79-feature EA-IDS pipeline (imputer, scaler, models).
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVAL_DIR = PROJECT_ROOT / "captures" / "evaluation"
PCAP_DIR = PROJECT_ROOT / "captures" / "test_pcap"
MODEL_DIR = PROJECT_ROOT / "models" / "ea_ids"
AUDIT_REPORT_PATH = EVAL_DIR / "pcap_feature_fidelity_audit.md"

FLOW_PYTHON = PROJECT_ROOT / ".venv-flow" / "Scripts" / "python.exe"
PY_EXE = FLOW_PYTHON if FLOW_PYTHON.exists() else Path(sys.executable)


# ── Test Suite 1: Feature Audit Artifact Coverage ────────────────────────────


class TestFeatureAuditArtifact:
    """Verify that the 79-feature audit artifact is comprehensive and accurate."""

    def test_audit_report_exists_and_contains_all_79_features(self):
        assert AUDIT_REPORT_PATH.exists(), f"Audit report missing: {AUDIT_REPORT_PATH}"
        content = AUDIT_REPORT_PATH.read_text(encoding="utf-8")

        with open(MODEL_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
            canonical_features = json.load(f)
        assert len(canonical_features) == 79

        # Ensure every single canonical feature name is present in the audit document
        for feat in canonical_features:
            assert f"`{feat}`" in content, f"Feature `{feat}` not audited in report"

    def test_audit_report_investigates_six_bulk_features(self):
        content = AUDIT_REPORT_PATH.read_text(encoding="utf-8")
        bulk_features = [
            "Fwd Bytes/Bulk Avg",
            "Fwd Packet/Bulk Avg",
            "Fwd Bulk Rate Avg",
            "Bwd Bytes/Bulk Avg",
            "Bwd Packet/Bulk Avg",
            "Bwd Bulk Rate Avg",
        ]
        for bf in bulk_features:
            assert bf in content, f"Bulk feature {bf} must be investigated in audit report"

        assert "BULK_BOUND" in content
        assert "CLUMP_TIMEOUT" in content
        assert "95.85%" in content or "95.8" in content  # Empirical zero frequency in CIC-IDS2017


# ── Test Suite 2: Feature Extraction Fidelity & Bug Fixes ────────────────────


class TestFeatureExtractionFidelity:
    """Verify specific bug fixes and fidelity improvements in extract_pcap_flows.py."""

    def test_initial_tcp_windows_and_no_reverse_overwrite(self, tmp_path):
        """Verify that reverse TCP window is latched from first packet, not overwritten by subsequent packets."""
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, r'{PROJECT_ROOT}')
from scapy.layers.l2 import Ether
from scapy.layers.inet import IP, TCP
from scapy.utils import wrpcap
from extract_pcap_flows import extract_flows_from_pcap
import csv

pcap_path = Path(r'{tmp_path}') / 'test_win.pcap'
csv_path = Path(r'{tmp_path}') / 'test_win.csv'

# Forward SYN (win=65535), Reverse SYN-ACK (win=28960), Reverse ACK (win=1000)
pkts = [
    Ether() / IP(src='192.168.1.10', dst='10.0.0.1') / TCP(sport=50000, dport=80, flags='S', window=65535),
    Ether() / IP(src='10.0.0.1', dst='192.168.1.10') / TCP(sport=80, dport=50000, flags='SA', window=28960),
    Ether() / IP(src='10.0.0.1', dst='192.168.1.10') / TCP(sport=80, dport=50000, flags='A', window=1000),
]
wrpcap(str(pcap_path), pkts)

extract_flows_from_pcap(pcap_path, csv_path)

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    row = next(reader)

# Forward init win must be 65535, Backward init win must be 28960 (NOT 1000)
assert int(row['init_fwd_win_byts']) == 65535, f"Expected 65535, got {{row['init_fwd_win_byts']}}"
assert int(row['init_bwd_win_byts']) == 28960, f"Expected 28960 (initial), got {{row['init_bwd_win_byts']}} (overwritten)"
print("WIN_TEST_PASSED")
"""
        res = subprocess.run([str(PY_EXE), "-c", script], capture_output=True, text=True)
        assert res.returncode == 0, f"Window test failed:\n{res.stderr}"
        assert "WIN_TEST_PASSED" in res.stdout

    def test_single_interval_iat_calculation(self, tmp_path):
        """Verify that a 2-packet flow yields the actual delta-t as IAT total and mean, not zero."""
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, r'{PROJECT_ROOT}')
from scapy.layers.l2 import Ether
from scapy.layers.inet import IP, TCP
from scapy.utils import wrpcap
from extract_pcap_flows import extract_flows_from_pcap
import csv

pcap_path = Path(r'{tmp_path}') / 'test_iat.pcap'
csv_path = Path(r'{tmp_path}') / 'test_iat.csv'

p1 = Ether() / IP(src='192.168.1.10', dst='10.0.0.1') / TCP(sport=50000, dport=80, flags='S')
p1.time = 1700000000.0
p2 = Ether() / IP(src='192.168.1.10', dst='10.0.0.1') / TCP(sport=50000, dport=80, flags='A')
p2.time = 1700000000.050  # 50 ms = 50,000 us

wrpcap(str(pcap_path), [p1, p2])
extract_flows_from_pcap(pcap_path, csv_path)

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    row = next(reader)

fwd_iat = float(row['fwd_iat_tot'])
assert abs(fwd_iat - 50000.0) < 1.0, f"Expected 50000 us, got {{fwd_iat}}"
assert abs(float(row['fwd_iat_mean']) - 50000.0) < 1.0
assert abs(float(row['fwd_iat_max']) - 50000.0) < 1.0
assert abs(float(row['fwd_iat_min']) - 50000.0) < 1.0
assert float(row['fwd_iat_std']) == 0.0
print("IAT_TEST_PASSED")
"""
        res = subprocess.run([str(PY_EXE), "-c", script], capture_output=True, text=True)
        assert res.returncode == 0, f"IAT calculation failed:\n{res.stderr}"
        assert "IAT_TEST_PASSED" in res.stdout


# ── Test Suite 3: Offline PCAP Fixtures & Protocol Edge Cases ────────────────


class TestOfflinePcapProtocolEdgeCases:
    """Validate extraction behavior on varied synthetic and authentic offline fixtures."""

    def test_udp_flow_extraction(self, tmp_path):
        """Verify UDP flows have protocol 17, 8-byte headers, and 0 TCP flags/windows."""
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, r'{PROJECT_ROOT}')
from scapy.layers.l2 import Ether
from scapy.layers.inet import IP, UDP
from scapy.utils import wrpcap
from extract_pcap_flows import extract_flows_from_pcap
import csv

pcap_path = Path(r'{tmp_path}') / 'test_udp.pcap'
csv_path = Path(r'{tmp_path}') / 'test_udp.csv'

p1 = Ether() / IP(src='192.168.1.10', dst='8.8.8.8') / UDP(sport=53535, dport=53)
p1.time = 1700000000.0
p2 = Ether() / IP(src='8.8.8.8', dst='192.168.1.10') / UDP(sport=53, dport=53535)
p2.time = 1700000000.010

wrpcap(str(pcap_path), [p1, p2])
extract_flows_from_pcap(pcap_path, csv_path)

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    row = next(reader)

assert int(row['protocol']) == 17
assert int(row['fwd_header_len']) == 8
assert int(row['bwd_header_len']) == 8
assert int(row['fwd_seg_size_min']) == 8
assert int(row['init_fwd_win_byts']) == 0
assert int(row['init_bwd_win_byts']) == 0
assert int(row['syn_flag_cnt']) == 0
print("UDP_TEST_PASSED")
"""
        res = subprocess.run([str(PY_EXE), "-c", script], capture_output=True, text=True)
        assert res.returncode == 0, f"UDP test failed:\n{res.stderr}"
        assert "UDP_TEST_PASSED" in res.stdout

    def test_single_packet_zero_duration_flow(self, tmp_path):
        """Verify single-packet flow produces zero duration and safe rates (no div by zero)."""
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, r'{PROJECT_ROOT}')
from scapy.layers.l2 import Ether
from scapy.layers.inet import IP, TCP
from scapy.utils import wrpcap
from extract_pcap_flows import extract_flows_from_pcap
import csv

pcap_path = Path(r'{tmp_path}') / 'test_single.pcap'
csv_path = Path(r'{tmp_path}') / 'test_single.csv'

p = Ether() / IP(src='10.0.0.5', dst='10.0.0.1') / TCP(sport=40000, dport=443, flags='S', window=1024)
wrpcap(str(pcap_path), [p])
extract_flows_from_pcap(pcap_path, csv_path)

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    row = next(reader)

assert float(row['flow_duration']) == 0.0
assert float(row['flow_byts_s']) == 0.0
assert float(row['flow_pkts_s']) == 0.0
assert int(row['tot_fwd_pkts']) == 1
assert int(row['tot_bwd_pkts']) == 0
assert int(row['init_fwd_win_byts']) == 1024
assert int(row['init_bwd_win_byts']) == 0
print("SINGLE_PKT_TEST_PASSED")
"""
        res = subprocess.run([str(PY_EXE), "-c", script], capture_output=True, text=True)
        assert res.returncode == 0, f"Single packet test failed:\n{res.stderr}"
        assert "SINGLE_PKT_TEST_PASSED" in res.stdout

    def test_empty_pcap_raises_clear_error(self, tmp_path):
        """Verify an empty PCAP file (0 bytes) raises a clear ValueError."""
        empty_pcap = tmp_path / "empty.pcap"
        empty_pcap.write_bytes(b"")

        from replay_pcap_ea_ids import extract_raw_flows

        with pytest.raises((ValueError, RuntimeError), match="empty"):
            extract_raw_flows(empty_pcap)

    def test_malformed_pcap_raises_clear_error(self, tmp_path):
        """Verify a corrupt PCAP file raises a clear error without hanging."""
        corrupt_pcap = tmp_path / "corrupt.pcap"
        corrupt_pcap.write_bytes(b"NOT_A_VALID_PCAP_HEADER_DATA_STREAM_CORRUPT")

        from replay_pcap_ea_ids import extract_raw_flows

        with pytest.raises((ValueError, RuntimeError)):
            extract_raw_flows(corrupt_pcap)


# ── Test Suite 4: Bulk-Flow Threshold Evaluation ─────────────────────────────


class TestBulkFlowEvaluation:
    """Verify that bulk flows are populated when burst conditions are met and 0 when not."""

    def test_bulk_features_active_when_burst_threshold_met(self, tmp_path):
        """Verify that 4 consecutive payload packets arriving within 1 ms trigger bulk tracking."""
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, r'{PROJECT_ROOT}')
from scapy.layers.l2 import Ether
from scapy.layers.inet import IP, TCP
from scapy.packet import Raw
from scapy.utils import wrpcap
from extract_pcap_flows import extract_flows_from_pcap
import csv

pcap_path = Path(r'{tmp_path}') / 'test_bulk.pcap'
csv_path = Path(r'{tmp_path}') / 'test_bulk.csv'

# 5 consecutive forward packets with payload, 200 microseconds apart (< 1000 us clump timeout)
pkts = []
for i in range(5):
    p = Ether() / IP(src='192.168.1.10', dst='10.0.0.1') / TCP(sport=50000, dport=80, flags='PA') / Raw(load=b'X' * 500)
    p.time = 1700000000.0 + (i * 0.0002)  # 200 us apart
    pkts.append(p)

wrpcap(str(pcap_path), pkts)
extract_flows_from_pcap(pcap_path, csv_path)

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    row = next(reader)

fwd_byts_bulk = float(row['fwd_byts_b_avg'])
fwd_pkts_bulk = float(row['fwd_pkts_b_avg'])
assert fwd_byts_bulk > 0, f"Expected positive bytes/bulk, got {{fwd_byts_bulk}}"
assert fwd_pkts_bulk >= 4, f"Expected at least 4 pkts/bulk, got {{fwd_pkts_bulk}}"
print("BULK_TRIGGER_TEST_PASSED")
"""
        res = subprocess.run([str(PY_EXE), "-c", script], capture_output=True, text=True)
        assert res.returncode == 0, f"Bulk trigger test failed:\n{res.stderr}"
        assert "BULK_TRIGGER_TEST_PASSED" in res.stdout

    def test_bulk_features_zero_when_gap_exceeds_timeout(self, tmp_path):
        """Verify that packets separated by > 1 ms reset clump and evaluate to 0 bulk."""
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, r'{PROJECT_ROOT}')
from scapy.layers.l2 import Ether
from scapy.layers.inet import IP, TCP
from scapy.packet import Raw
from scapy.utils import wrpcap
from extract_pcap_flows import extract_flows_from_pcap
import csv

pcap_path = Path(r'{tmp_path}') / 'test_nobulk.pcap'
csv_path = Path(r'{tmp_path}') / 'test_nobulk.csv'

# 5 forward packets, but 10 ms apart (> 1 ms clump timeout)
pkts = []
for i in range(5):
    p = Ether() / IP(src='192.168.1.10', dst='10.0.0.1') / TCP(sport=50000, dport=80, flags='PA') / Raw(load=b'X' * 500)
    p.time = 1700000000.0 + (i * 0.010)  # 10,000 us apart
    pkts.append(p)

wrpcap(str(pcap_path), pkts)
extract_flows_from_pcap(pcap_path, csv_path)

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    row = next(reader)

assert float(row['fwd_byts_b_avg']) == 0.0
assert float(row['fwd_pkts_b_avg']) == 0.0
assert float(row['fwd_blk_rate_avg']) == 0.0
print("NO_BULK_TEST_PASSED")
"""
        res = subprocess.run([str(PY_EXE), "-c", script], capture_output=True, text=True)
        assert res.returncode == 0, f"No bulk test failed:\n{res.stderr}"
        assert "NO_BULK_TEST_PASSED" in res.stdout


# ── Test Suite 5: Prediction Safeguards & Reporting ──────────────────────────


class TestReplaySafeguardsAndReporting:
    """Verify that replay explicitly marks predictions as model output, not ground truth."""

    def test_replay_summary_reports_required_telemetry_and_safeguards(self):
        from replay_pcap_ea_ids import run_pcap_replay

        pcap_path = PCAP_DIR / "initial_test.pcap"
        assert pcap_path.exists()

        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "predictions.csv"
            log_df, summary = run_pcap_replay(pcap_path, out_csv, mode="tree", project_root=PROJECT_ROOT)

            # Safeguards verification
            assert summary["is_ground_truth"] is False
            assert "UNLABELED_MODEL_PREDICTIONS" in summary["ground_truth_status"]
            assert "NONE" in summary["accuracy_claim"]

            # Flow telemetry
            assert summary["flows_extracted"] == len(log_df) == 169
            assert summary["flows_accepted"] == 169
            assert summary["flows_rejected"] == 0
            assert summary["missing_feature_counts"] == 0
            assert summary["non_finite_feature_counts"] >= 0

            # Output artifact
            assert out_csv.exists()
            assert "predicted_label" in log_df.columns
            assert "leaf_support" in log_df.columns
            assert "per_flow_latency_ms" in log_df.columns

    def test_pipeline_integration_all_five_modes_with_extracted_pcap(self):
        """Verify that extracted PCAP flows are accepted by all 5 model pipeline modes."""
        from ea_ids_feature_adapter import adapt_cicflowmeter_to_ea_ids
        from ea_ids_pipeline import EAIDSPipeline
        from replay_pcap_ea_ids import extract_raw_flows

        raw_flows = extract_raw_flows(PCAP_DIR / "initial_test.pcap", project_root=PROJECT_ROOT)
        features_df, _ = adapt_cicflowmeter_to_ea_ids(raw_flows)

        assert features_df.shape[1] == 79

        for mode in ["tree", "cascade", "rf", "dnn", "dnn_weighted"]:
            pipe = EAIDSPipeline(project_root=PROJECT_ROOT, mode=mode, leaf_support_threshold=3)
            preds = pipe.predict(features_df)
            assert len(preds) == len(features_df)
            assert "predicted_label" in preds.columns
            assert preds["predicted_label"].isin(pipe.encoder.classes_).all()
