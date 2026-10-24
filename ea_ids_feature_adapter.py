"""
EA-IDS Feature Adapter
======================
Maps and validates network flow features extracted by CICFlowMeter to the
exact 79-feature schema required by the EA-IDS inference pipeline.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# ── 1-to-1 Mapping: CICFlowMeter snake_case -> EA-IDS Title Case ─────────────
CIC_TO_EA_IDS_MAPPING: Dict[str, str] = {
    "src_port": "Src Port",
    "dst_port": "Dst Port",
    "protocol": "Protocol",
    "flow_duration": "Flow Duration",
    "tot_fwd_pkts": "Total Fwd Packet",
    "tot_bwd_pkts": "Total Bwd packets",
    "totlen_fwd_pkts": "Total Length of Fwd Packet",
    "totlen_bwd_pkts": "Total Length of Bwd Packet",
    "fwd_pkt_len_max": "Fwd Packet Length Max",
    "fwd_pkt_len_min": "Fwd Packet Length Min",
    "fwd_pkt_len_mean": "Fwd Packet Length Mean",
    "fwd_pkt_len_std": "Fwd Packet Length Std",
    "bwd_pkt_len_max": "Bwd Packet Length Max",
    "bwd_pkt_len_min": "Bwd Packet Length Min",
    "bwd_pkt_len_mean": "Bwd Packet Length Mean",
    "bwd_pkt_len_std": "Bwd Packet Length Std",
    "flow_byts_s": "Flow Bytes/s",
    "flow_pkts_s": "Flow Packets/s",
    "flow_iat_mean": "Flow IAT Mean",
    "flow_iat_std": "Flow IAT Std",
    "flow_iat_max": "Flow IAT Max",
    "flow_iat_min": "Flow IAT Min",
    "fwd_iat_tot": "Fwd IAT Total",
    "fwd_iat_mean": "Fwd IAT Mean",
    "fwd_iat_std": "Fwd IAT Std",
    "fwd_iat_max": "Fwd IAT Max",
    "fwd_iat_min": "Fwd IAT Min",
    "bwd_iat_tot": "Bwd IAT Total",
    "bwd_iat_mean": "Bwd IAT Mean",
    "bwd_iat_std": "Bwd IAT Std",
    "bwd_iat_max": "Bwd IAT Max",
    "bwd_iat_min": "Bwd IAT Min",
    "fwd_psh_flags": "Fwd PSH Flags",
    "bwd_psh_flags": "Bwd PSH Flags",
    "fwd_urg_flags": "Fwd URG Flags",
    "bwd_urg_flags": "Bwd URG Flags",
    "fwd_header_len": "Fwd Header Length",
    "bwd_header_len": "Bwd Header Length",
    "fwd_pkts_s": "Fwd Packets/s",
    "bwd_pkts_s": "Bwd Packets/s",
    "pkt_len_min": "Packet Length Min",
    "pkt_len_max": "Packet Length Max",
    "pkt_len_mean": "Packet Length Mean",
    "pkt_len_std": "Packet Length Std",
    "pkt_len_var": "Packet Length Variance",
    "fin_flag_cnt": "FIN Flag Count",
    "syn_flag_cnt": "SYN Flag Count",
    "rst_flag_cnt": "RST Flag Count",
    "psh_flag_cnt": "PSH Flag Count",
    "ack_flag_cnt": "ACK Flag Count",
    "urg_flag_cnt": "URG Flag Count",
    "cwr_flag_count": "CWR Flag Count",
    "ece_flag_cnt": "ECE Flag Count",
    "down_up_ratio": "Down/Up Ratio",
    "pkt_size_avg": "Average Packet Size",
    "fwd_seg_size_avg": "Fwd Segment Size Avg",
    "bwd_seg_size_avg": "Bwd Segment Size Avg",
    "fwd_byts_b_avg": "Fwd Bytes/Bulk Avg",
    "fwd_pkts_b_avg": "Fwd Packet/Bulk Avg",
    "fwd_blk_rate_avg": "Fwd Bulk Rate Avg",
    "bwd_byts_b_avg": "Bwd Bytes/Bulk Avg",
    "bwd_pkts_b_avg": "Bwd Packet/Bulk Avg",
    "bwd_blk_rate_avg": "Bwd Bulk Rate Avg",
    "subflow_fwd_pkts": "Subflow Fwd Packets",
    "subflow_fwd_byts": "Subflow Fwd Bytes",
    "subflow_bwd_pkts": "Subflow Bwd Packets",
    "subflow_bwd_byts": "Subflow Bwd Bytes",
    "init_fwd_win_byts": "FWD Init Win Bytes",
    "init_bwd_win_byts": "Bwd Init Win Bytes",
    "fwd_act_data_pkts": "Fwd Act Data Pkts",
    "fwd_seg_size_min": "Fwd Seg Size Min",
    "active_mean": "Active Mean",
    "active_std": "Active Std",
    "active_max": "Active Max",
    "active_min": "Active Min",
    "idle_mean": "Idle Mean",
    "idle_std": "Idle Std",
    "idle_max": "Idle Max",
    "idle_min": "Idle Min",
}

# Reverse mapping: EA-IDS Title Case -> CICFlowMeter snake_case
EA_IDS_TO_CIC_MAPPING: Dict[str, str] = {v: k for k, v in CIC_TO_EA_IDS_MAPPING.items()}

# Standard 5-tuple & flow metadata columns
METADATA_COLUMNS = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]


def load_canonical_feature_names(config_path: Optional[Union[str, Path]] = None) -> List[str]:
    """Load the ordered list of 79 feature names from feature_columns.json."""
    if config_path is None:
        local_path = Path(__file__).resolve().parent / "models" / "ea_ids" / "feature_columns.json"
        if local_path.exists():
            config_path = local_path
        else:
            config_path = Path(__file__).resolve().parent / "feature_columns.json"
    elif Path(config_path).is_dir():
        config_path = Path(config_path) / "feature_columns.json"

    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "feature_columns" in data:
            return data["feature_columns"]
        elif "features" in data:
            return data["features"]
    return data


def adapt_cicflowmeter_to_ea_ids(
    flow_data: Union[List[dict], pd.DataFrame],
    feature_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Adapt raw CICFlowMeter output to EA-IDS model-compatible DataFrame.

    Parameters
    ----------
    flow_data : Union[list[dict], pd.DataFrame]
        Extracted flow dictionaries or DataFrame.
    feature_columns : Optional[list[str]]
        Expected 79 ordered features. If None, loads from feature_columns.json.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        ``(features_df, metadata_df)``
        - ``features_df``: DataFrame with exactly 79 numeric columns in canonical order.
        - ``metadata_df``: DataFrame with flow identifiers (IPs, ports, protocol, timestamp).

    Raises
    ------
    ValueError
        If required features are missing or if input is empty.
    """
    if isinstance(flow_data, list):
        if not flow_data:
            raise ValueError("Input flow list is empty.")
        df = pd.DataFrame(flow_data)
    elif isinstance(flow_data, pd.DataFrame):
        if flow_data.empty:
            raise ValueError("Input DataFrame is empty.")
        df = flow_data.copy()
    else:
        raise TypeError("flow_data must be a list of dictionaries or a pandas DataFrame.")

    if feature_columns is None:
        feature_columns = load_canonical_feature_names()

    # Extract metadata columns if present
    meta_cols_present = [col for col in METADATA_COLUMNS if col in df.columns]
    metadata_df = df[meta_cols_present].copy() if meta_cols_present else pd.DataFrame(index=df.index)

    # Determine whether input columns match EA-IDS Title Case or CICFlowMeter snake_case
    ea_matches = [c for c in feature_columns if c in df.columns]
    cic_matches = [c for c in EA_IDS_TO_CIC_MAPPING.values() if c in df.columns]

    if len(ea_matches) >= len(cic_matches) and len(ea_matches) > 0:
        # Title Case EA-IDS / CICIDS2017 features
        missing = [f for f in feature_columns if f not in df.columns]
        if missing:
            preview = ", ".join(missing[:5])
            suffix = f" ... and {len(missing) - 5} more" if len(missing) > 5 else ""
            if len(ea_matches) == 54 or (len(df.columns) == 54 and len(ea_matches) > 40):
                raise ValueError(
                    f"Legacy 54-feature CSV detected ({len(ea_matches)} features match legacy schema). "
                    f"The active EA-IDS pipeline requires all 79 canonical features. "
                    f"Missing {len(missing)} feature(s): {preview}{suffix}."
                )
            raise ValueError(f"Missing {len(missing)} canonical EA-IDS feature(s): {preview}{suffix}.")
        features_df = df[feature_columns].copy()
    else:
        # Check against CICFlowMeter snake_case mapping
        missing_cic = []
        for ea_name in feature_columns:
            cic_name = EA_IDS_TO_CIC_MAPPING.get(ea_name)
            if cic_name is None or cic_name not in df.columns:
                missing_cic.append(f"{ea_name} (expected '{cic_name}')")

        if missing_cic:
            preview = ", ".join(missing_cic[:5])
            suffix = f" ... and {len(missing_cic) - 5} more" if len(missing_cic) > 5 else ""
            raise ValueError(f"Missing {len(missing_cic)} required feature(s) from CICFlowMeter: {preview}{suffix}.")

        # Rename to EA-IDS canonical names
        features_df = pd.DataFrame(index=df.index)
        for ea_name in feature_columns:
            cic_name = EA_IDS_TO_CIC_MAPPING[ea_name]
            features_df[ea_name] = df[cic_name]

    # Coerce to numeric
    for col in features_df.columns:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce")

    # Replace infinite values with NaN for imputer
    features_df = features_df.replace([np.inf, -np.inf], np.nan)

    return features_df, metadata_df
