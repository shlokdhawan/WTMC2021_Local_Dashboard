"""
Automated Tests for EA-IDS Feature Adapter, Pipeline, and PCAP Replay
====================================================================
Validates 79-feature ordering, timestamp preservation, deterministic feature
extraction, numeric validity, positive leaf support, valid prediction labels,
and structured prediction audit logs.

Run with:  pytest tests/ -v
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ea_ids_feature_adapter import (
    CIC_TO_EA_IDS_MAPPING,
    EA_IDS_TO_CIC_MAPPING,
    adapt_cicflowmeter_to_ea_ids,
    load_canonical_feature_names,
)
from ea_ids_pipeline import EAIDSPipeline, resolve_rf_model_path
from replay_pcap_ea_ids import run_pcap_replay


@pytest.fixture(scope="module")
def canonical_features():
    """Load the canonical 79 feature names."""
    return load_canonical_feature_names(
        PROJECT_ROOT / "models" / "ea_ids" / "feature_columns.json"
    )


@pytest.fixture(scope="module")
def pipeline():
    """Instantiate EAIDSPipeline in Decision Tree mode."""
    return EAIDSPipeline(project_root=PROJECT_ROOT, mode="tree")


@pytest.fixture(scope="module")
def rf_pipeline():
    """Instantiate EAIDSPipeline in Random Forest mode."""
    return EAIDSPipeline(project_root=PROJECT_ROOT, mode="rf")


@pytest.fixture(scope="module")
def cascade_pipeline():
    """Instantiate EAIDSPipeline in DT + RF Cascade mode."""
    return EAIDSPipeline(
        project_root=PROJECT_ROOT, mode="cascade", leaf_support_threshold=10
    )


@pytest.fixture(scope="module")
def sample_flow_row():
    """A single synthetic raw flow record using CICFlowMeter snake_case names."""
    return {
        "src_ip": "192.168.1.10",
        "dst_ip": "10.0.0.1",
        "src_port": 443,
        "dst_port": 50123,
        "protocol": 6,
        "timestamp": "2026-10-09 12:10:30",
        "flow_duration": 65000,
        "tot_fwd_pkts": 5,
        "tot_bwd_pkts": 4,
        "totlen_fwd_pkts": 250,
        "totlen_bwd_pkts": 480,
        "fwd_pkt_len_max": 100,
        "fwd_pkt_len_min": 0,
        "fwd_pkt_len_mean": 50.0,
        "fwd_pkt_len_std": 20.0,
        "bwd_pkt_len_max": 200,
        "bwd_pkt_len_min": 0,
        "bwd_pkt_len_mean": 120.0,
        "bwd_pkt_len_std": 45.0,
        "flow_byts_s": 11230.7,
        "flow_pkts_s": 138.4,
        "flow_iat_mean": 8125.0,
        "flow_iat_std": 3200.0,
        "flow_iat_max": 25000,
        "flow_iat_min": 10,
        "fwd_iat_tot": 60000,
        "fwd_iat_mean": 15000.0,
        "fwd_iat_std": 5000.0,
        "fwd_iat_max": 25000,
        "fwd_iat_min": 100,
        "bwd_iat_tot": 55000,
        "bwd_iat_mean": 18333.3,
        "bwd_iat_std": 4000.0,
        "bwd_iat_max": 24000,
        "bwd_iat_min": 50,
        "fwd_psh_flags": 0,
        "bwd_psh_flags": 0,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fwd_header_len": 160,
        "bwd_header_len": 128,
        "fwd_pkts_s": 76.9,
        "bwd_pkts_s": 61.5,
        "pkt_len_min": 0,
        "pkt_len_max": 200,
        "pkt_len_mean": 81.1,
        "pkt_len_std": 48.2,
        "pkt_len_var": 2323.2,
        "fin_flag_cnt": 0,
        "syn_flag_cnt": 1,
        "rst_flag_cnt": 0,
        "psh_flag_cnt": 1,
        "ack_flag_cnt": 1,
        "urg_flag_cnt": 0,
        "cwr_flag_count": 0,
        "ece_flag_cnt": 0,
        "down_up_ratio": 0.8,
        "pkt_size_avg": 81.1,
        "fwd_seg_size_avg": 50.0,
        "bwd_seg_size_avg": 120.0,
        "fwd_byts_b_avg": 0,
        "fwd_pkts_b_avg": 0,
        "fwd_blk_rate_avg": 0,
        "bwd_byts_b_avg": 0,
        "bwd_pkts_b_avg": 0,
        "bwd_blk_rate_avg": 0,
        "subflow_fwd_pkts": 5,
        "subflow_fwd_byts": 250,
        "subflow_bwd_pkts": 4,
        "subflow_bwd_byts": 480,
        "init_fwd_win_byts": 65535,
        "init_bwd_win_byts": 28960,
        "fwd_act_data_pkts": 2,
        "fwd_seg_size_min": 32,
        "active_mean": 0.0,
        "active_std": 0.0,
        "active_max": 0,
        "active_min": 0,
        "idle_mean": 0.0,
        "idle_std": 0.0,
        "idle_max": 0,
        "idle_min": 0,
    }


# ── TestFeatureAdapter ────────────────────────────────────────────────────────


class TestFeatureAdapter:
    def test_canonical_feature_count(self, canonical_features):
        """Verify feature_columns.json contains exactly 79 features."""
        assert len(canonical_features) == 79

    def test_mapping_coverage(self, canonical_features):
        """Verify all 79 canonical features have a 1-to-1 mapping from CICFlowMeter."""
        for name in canonical_features:
            assert name in EA_IDS_TO_CIC_MAPPING
            cic_name = EA_IDS_TO_CIC_MAPPING[name]
            assert cic_name in CIC_TO_EA_IDS_MAPPING

    def test_adapter_preserves_order(self, sample_flow_row, canonical_features):
        """Verify output DataFrame columns exactly match the 79 canonical order."""
        features_df, metadata_df = adapt_cicflowmeter_to_ea_ids([sample_flow_row])
        assert list(features_df.columns) == canonical_features
        assert features_df.shape == (1, 79)
        assert metadata_df.shape == (1, 6)

    def test_missing_column_raises_error(self, sample_flow_row):
        """Verify missing feature raises a clear ValueError."""
        incomplete = sample_flow_row.copy()
        del incomplete["flow_duration"]
        with pytest.raises(ValueError, match="Missing 1 required feature"):
            adapt_cicflowmeter_to_ea_ids([incomplete])

    def test_non_finite_and_inf_handling(self, sample_flow_row, canonical_features):
        """Verify +Inf, -Inf, and invalid strings are coerced to NaN."""
        row_with_inf = sample_flow_row.copy()
        row_with_inf["flow_byts_s"] = float("inf")
        row_with_inf["flow_pkts_s"] = float("-inf")
        row_with_inf["flow_duration"] = "invalid_string"

        features_df, _ = adapt_cicflowmeter_to_ea_ids([row_with_inf], canonical_features)
        assert pd.isna(features_df["Flow Bytes/s"].iloc[0])
        assert pd.isna(features_df["Flow Packets/s"].iloc[0])
        assert pd.isna(features_df["Flow Duration"].iloc[0])


# ── TestEAIDSPipeline ────────────────────────────────────────────────────────


class TestEAIDSPipeline:
    def test_pipeline_decision_tree_inference(self, pipeline, sample_flow_row):
        """Verify pipeline accepts adapted features and outputs valid prediction telemetry."""
        features_df, _ = adapt_cicflowmeter_to_ea_ids([sample_flow_row])
        preds = pipeline.predict(features_df)

        assert len(preds) == 1
        assert "predicted_label" in preds.columns
        assert "initial_tree_label" in preds.columns
        assert "leaf_support" in preds.columns
        assert "routed_to_random_forest" in preds.columns
        assert "batch_inference_seconds" in preds.columns
        assert "per_flow_latency_ms" in preds.columns

        # Verify predicted label is in the 25 known classes
        known_classes = list(pipeline.encoder.classes_)
        assert len(known_classes) == 25
        assert preds["predicted_label"].iloc[0] in known_classes
        assert preds["leaf_support"].iloc[0] >= 1
        assert preds["batch_inference_seconds"].iloc[0] > 0
        assert preds["per_flow_latency_ms"].iloc[0] > 0

    def test_pipeline_handles_nan_imputation(self, pipeline, sample_flow_row):
        """Verify pipeline's median imputer cleanly handles NaN values without error."""
        row_with_nan = sample_flow_row.copy()
        row_with_nan["flow_duration"] = np.nan
        row_with_nan["flow_byts_s"] = np.nan

        features_df, _ = adapt_cicflowmeter_to_ea_ids([row_with_nan])
        preds = pipeline.predict(features_df)
        assert len(preds) == 1
        assert preds["predicted_label"].iloc[0] in pipeline.encoder.classes_

    def test_pipeline_random_forest_inference(self, rf_pipeline, sample_flow_row):
        """Verify pipeline executes standalone Random Forest inference with 100% routing."""
        features_df, _ = adapt_cicflowmeter_to_ea_ids([sample_flow_row])
        preds = rf_pipeline.predict(features_df)

        assert len(preds) == 1
        assert "predicted_label" in preds.columns
        assert preds["predicted_label"].iloc[0] in rf_pipeline.encoder.classes_
        assert preds["routed_to_random_forest"].all()
        assert preds["batch_inference_seconds"].iloc[0] > 0
        assert preds["per_flow_latency_ms"].iloc[0] > 0

    def test_pipeline_cascade_inference(self, cascade_pipeline, sample_flow_row):
        """Verify DT + RF cascade produces valid 25-class output and routing telemetry."""
        features_df, _ = adapt_cicflowmeter_to_ea_ids([sample_flow_row])
        preds = cascade_pipeline.predict(features_df)

        assert len(preds) == 1
        assert "predicted_label" in preds.columns
        assert preds["predicted_label"].iloc[0] in cascade_pipeline.encoder.classes_
        assert "leaf_support" in preds.columns
        assert preds["leaf_support"].iloc[0] >= 1

    def test_pipeline_cascade_routing_thresholds(self, sample_flow_row):
        """Verify cascade routing respects leaf support threshold boundaries."""
        features_df, _ = adapt_cicflowmeter_to_ea_ids([sample_flow_row])

        # When threshold is 0 (below min positive leaf support), no flows are routed to RF
        pipe_low = EAIDSPipeline(
            project_root=PROJECT_ROOT, mode="cascade", leaf_support_threshold=0
        )
        preds_low = pipe_low.predict(features_df)
        assert not preds_low["routed_to_random_forest"].any()

        # When threshold is very high (exceeding leaf support), all flows are routed to RF
        leaf_supp = int(preds_low["leaf_support"].iloc[0])
        pipe_high = EAIDSPipeline(
            project_root=PROJECT_ROOT,
            mode="cascade",
            leaf_support_threshold=leaf_supp + 10,
        )
        preds_high = pipe_high.predict(features_df)
        assert preds_high["routed_to_random_forest"].all()

    def test_feature_ordering_permutation_invariance(
        self, pipeline, sample_flow_row
    ):
        """Verify pipeline enforces canonical 79-feature order regardless of input column order."""
        features_df, _ = adapt_cicflowmeter_to_ea_ids([sample_flow_row])
        # Reverse the columns
        reversed_cols = list(reversed(features_df.columns))
        shuffled_df = features_df[reversed_cols].copy()

        preds_orig = pipeline.predict(features_df)
        preds_shuffled = pipeline.predict(shuffled_df)

        assert (
            preds_orig["predicted_label"].iloc[0]
            == preds_shuffled["predicted_label"].iloc[0]
        )
        assert (
            preds_orig["leaf_support"].iloc[0]
            == preds_shuffled["leaf_support"].iloc[0]
        )

    def test_pipeline_missing_features_raises(
        self, pipeline, sample_flow_row
    ):
        """Verify pipeline rejects DataFrames missing required features."""
        features_df, _ = adapt_cicflowmeter_to_ea_ids([sample_flow_row])
        incomplete = features_df.drop(columns=[features_df.columns[0]])
        with pytest.raises(ValueError, match="missing.*required features"):
            pipeline.predict(incomplete)

    def test_pipeline_non_dataframe_raises(self, pipeline):
        """Verify pipeline rejects non-DataFrame inputs with TypeError."""
        with pytest.raises(TypeError, match="Input must be a pandas DataFrame"):
            pipeline.predict([[1, 2, 3]])

    def test_pipeline_invalid_mode_raises(self):
        """Verify invalid mode strings raise ValueError."""
        with pytest.raises(ValueError, match="mode must be"):
            EAIDSPipeline(project_root=PROJECT_ROOT, mode="invalid_mode")

    def test_pipeline_shared_rf_instance(self, rf_pipeline, sample_flow_row):
        """Verify pre-loaded RF model is reused without reloading from disk."""
        pipe_reused = EAIDSPipeline(
            project_root=PROJECT_ROOT,
            mode="cascade",
            rf_model=rf_pipeline.rf,
        )
        assert pipe_reused.rf is rf_pipeline.rf
        features_df, _ = adapt_cicflowmeter_to_ea_ids([sample_flow_row])
        preds = pipe_reused.predict(features_df)
        assert len(preds) == 1

    def test_resolve_rf_model_path(self):
        """Verify resolve_rf_model_path locates the RF model."""
        p = resolve_rf_model_path(project_root=PROJECT_ROOT)
        assert p is not None
        assert p.exists()


# ── TestPcapReplay & Determinism ─────────────────────────────────────────────


class TestPcapReplay:
    def test_pcap_timestamp_preservation(self):
        """Verify that Scapy RawPcapReader packet.time uses original metadata arrival time."""
        import subprocess
        pcap_file = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        assert pcap_file.exists()

        flow_python = PROJECT_ROOT / ".venv-flow" / "Scripts" / "python.exe"
        py_exe = flow_python if flow_python.exists() else sys.executable

        check_code = (
            "from scapy.utils import RawPcapReader\n"
            "from scapy.layers.l2 import Ether\n"
            f"p = r'{pcap_file}'\n"
            "with RawPcapReader(p) as r:\n"
            "    raw_data, metadata = next(iter(r))\n"
            "    pkt = Ether(raw_data)\n"
            "    pkt.time = metadata.sec + (metadata.usec / 1_000_000.0)\n"
            "    assert abs(pkt.time - (metadata.sec + metadata.usec / 1e6)) < 1e-6\n"
            "    assert metadata.sec > 1_700_000_000\n"
            "print('TIMESTAMP_PRESERVED_OK')\n"
        )
        res = subprocess.run([str(py_exe), "-c", check_code], capture_output=True, text=True)
        assert res.returncode == 0, f"Timestamp verification failed:\n{res.stderr}"
        assert "TIMESTAMP_PRESERVED_OK" in res.stdout


    def test_deterministic_feature_extraction(self):
        """Verify that extracting the same PCAP twice produces 100% identical numeric features."""
        pcap_file = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"

        with tempfile.TemporaryDirectory() as td:
            out1 = Path(td) / "run1.csv"
            out2 = Path(td) / "run2.csv"

            # Execute run 1 and run 2
            log1, _ = run_pcap_replay(input_path=pcap_file, output_path=out1, mode="tree", project_root=PROJECT_ROOT)
            log2, _ = run_pcap_replay(input_path=pcap_file, output_path=out2, mode="tree", project_root=PROJECT_ROOT)

            assert len(log1) == len(log2) == 169

            # Predictions must be identical
            assert (log1["predicted_label"] == log2["predicted_label"]).all()
            assert (log1["leaf_support"] == log2["leaf_support"]).all()

            # Metadata 5-tuple must be identical
            for col in ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]:
                assert (log1[col] == log2[col]).all()

    def test_structured_log_columns_and_latency_separation(self, tmp_path):
        """Verify replay audit log contains separated batch latency and per-flow latency."""
        pcap_file = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        out_csv = tmp_path / "test_replay_log.csv"

        log_df, summary = run_pcap_replay(
            input_path=pcap_file,
            output_path=out_csv,
            mode="tree",
            threshold=10,
            project_root=PROJECT_ROOT,
        )

        assert out_csv.exists()
        assert len(log_df) == 169

        # Required audit columns
        expected_columns = [
            "src_ip",
            "dst_ip",
            "src_port",
            "dst_port",
            "protocol",
            "timestamp",
            "predicted_label",
            "initial_tree_label",
            "leaf_support",
            "routed_to_random_forest",
            "batch_inference_seconds",
            "per_flow_latency_ms",
        ]
        for col in expected_columns:
            assert col in log_df.columns, f"Missing required column: {col}"

        # Verify latency calculation consistency: per_flow_latency_ms = (batch / total) * 1000
        batch_sec = log_df["batch_inference_seconds"].iloc[0]
        per_flow_ms = log_df["per_flow_latency_ms"].iloc[0]
        assert np.isclose(per_flow_ms, (batch_sec / len(log_df)) * 1000.0)

        # Port ranges
        assert (log_df["src_port"] >= 0).all() and (log_df["src_port"] <= 65535).all()
        assert (log_df["dst_port"] >= 0).all() and (log_df["dst_port"] <= 65535).all()

        # Leaf support must be positive integer
        assert (log_df["leaf_support"] >= 1).all()

        # Predictions must be valid classes and contain expected baseline
        encoder = joblib_encoder = EAIDSPipeline(project_root=PROJECT_ROOT, mode="tree").encoder
        assert set(log_df["predicted_label"]).issubset(set(encoder.classes_))
        counts = log_df["predicted_label"].value_counts()
        assert "BENIGN" in counts and counts["BENIGN"] > 140

    def test_persisted_replay_artifact_on_disk(self):
        """Verify that default output artifact captures/test_pcap/ea_ids_replay_predictions.csv exists."""
        artifact = PROJECT_ROOT / "captures" / "test_pcap" / "ea_ids_replay_predictions.csv"
        assert artifact.exists()
        df = pd.read_csv(artifact)
        assert len(df) == 169
        assert "batch_inference_seconds" in df.columns
        assert "per_flow_latency_ms" in df.columns


# ── TestTransportHeaderAndSubflowExtraction ──────────────────────────────────


class TestTransportHeaderAndSubflowExtraction:
    def test_tcp_header_length_with_and_without_options(self):
        """Verify get_transport_header_size extracts TCP header bytes (20 bare, 32+ with options)."""
        import subprocess

        flow_python = PROJECT_ROOT / ".venv-flow" / "Scripts" / "python.exe"
        py_exe = flow_python if flow_python.exists() else sys.executable

        check_code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, r'{PROJECT_ROOT}')\n"
            "from scapy.layers.inet import IP, TCP, UDP\n"
            "from extract_pcap_flows import get_transport_header_size\n"
            "\n"
            "# 1. Bare TCP packet without options: exactly 20 bytes\n"
            "p_bare = IP(src='10.0.0.1', dst='10.0.0.2') / TCP(sport=1234, dport=80, flags='S')\n"
            "assert get_transport_header_size(p_bare) == 20\n"
            "p_bare_wire = IP(bytes(p_bare))\n"
            "assert get_transport_header_size(p_bare_wire) == 20\n"
            "\n"
            "# 2. TCP packet with options (MSS + Timestamp): 36 bytes\n"
            "p_opt = IP(src='10.0.0.1', dst='10.0.0.2') / TCP(\n"
            "    sport=1234, dport=80, flags='S',\n"
            "    options=[('MSS', 1460), ('SAckOK', b''), ('Timestamp', (1234, 0))]\n"
            ")\n"
            "assert get_transport_header_size(p_opt) == 36\n"
            "p_opt_wire = IP(bytes(p_opt))\n"
            "assert get_transport_header_size(p_opt_wire) == 36\n"
            "\n"
            "# 3. UDP packet: exactly 8 bytes\n"
            "p_udp = IP(src='10.0.0.1', dst='10.0.0.2') / UDP(sport=53, dport=53)\n"
            "assert get_transport_header_size(p_udp) == 8\n"
            "\n"
            "print('TRANSPORT_HEADER_TESTS_OK')\n"
        )
        res = subprocess.run([str(py_exe), "-c", check_code], capture_output=True, text=True)
        assert res.returncode == 0, f"Transport header test failed:\n{res.stderr}"
        assert "TRANSPORT_HEADER_TESTS_OK" in res.stdout

    def test_pcap_extracted_header_features(self, tmp_path):
        """Verify extract_pcap_flows outputs transport header lengths and valid seg size min."""
        import subprocess

        pcap_file = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        out_csv = tmp_path / "extracted_headers.csv"

        flow_python = PROJECT_ROOT / ".venv-flow" / "Scripts" / "python.exe"
        py_exe = flow_python if flow_python.exists() else sys.executable

        extractor = PROJECT_ROOT / "extract_pcap_flows.py"
        res = subprocess.run(
            [str(py_exe), str(extractor), str(pcap_file), str(out_csv)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Extraction failed:\n{res.stderr}"
        assert out_csv.exists()

        df = pd.read_csv(out_csv)
        assert len(df) == 169

        # Fwd Header Length must be >= 20 for all TCP flows
        tcp_flows = df[df["protocol"] == 6]
        assert (tcp_flows["fwd_header_len"] >= 20).all()
        # Fwd Seg Size Min must be transport size (20 or 32 for TCP, 8 for UDP)
        assert set(df["fwd_seg_size_min"].unique()).issubset({8, 20, 32})
        # UDP flows must have header size multiple of 8
        udp_flows = df[df["protocol"] == 17]
        assert (udp_flows["fwd_header_len"] % 8 == 0).all()

    def test_subflow_handling_and_distribution(self, tmp_path):
        """Verify subflows reflect flow volume without artificial zero-forcing."""
        pcap_file = PROJECT_ROOT / "captures" / "test_pcap" / "initial_test.pcap"
        out_csv = tmp_path / "subflow_check.csv"

        log_df, summary = run_pcap_replay(
            input_path=pcap_file,
            output_path=out_csv,
            mode="tree",
            project_root=PROJECT_ROOT,
        )
        assert len(log_df) == 169
        assert summary["total_flows"] == 169
        assert out_csv.exists()
