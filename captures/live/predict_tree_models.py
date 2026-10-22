import csv
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path.cwd()
model_dir = Path.home() / "Downloads" / "results"
live_dir = root / "captures" / "live"

source_path = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else live_dir / "live_flows.csv"
)

out_dir = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else live_dir / "predictions"
)
out_dir.mkdir(parents=True, exist_ok=True)

source = pd.read_csv(source_path)

rf = joblib.load(model_dir / "random_forest_v2_model.pkl")
dt = joblib.load(model_dir / "decision_tree_v2_model.pkl")
encoder = joblib.load(model_dir / "label_encoder_v2.pkl")

mapping = {
    "Protocol": "protocol",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Fwd Packets Length Total": "totlen_fwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Std": "flow_iat_std",
    "Flow IAT Min": "flow_iat_min",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Min": "fwd_iat_min",
    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max",
    "Fwd PSH Flags": "fwd_psh_flags",
    "Bwd PSH Flags": "bwd_psh_flags",
    "Fwd URG Flags": "fwd_urg_flags",
    "Bwd URG Flags": "bwd_urg_flags",
    "Bwd Packets/s": "bwd_pkts_s",
    "Packet Length Min": "pkt_len_min",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Variance": "pkt_len_var",
    "FIN Flag Count": "fin_flag_cnt",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "CWE Flag Count": "cwr_flag_count",
    "ECE Flag Count": "ece_flag_cnt",
    "Down/Up Ratio": "down_up_ratio",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",
    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg",
    "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",
    "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Init Fwd Win Bytes": "init_fwd_win_byts",
    "Init Bwd Win Bytes": "init_bwd_win_byts",
    "Fwd Act Data Packets": "fwd_act_data_pkts",
    "Fwd Seg Size Min": "fwd_seg_size_min",
    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Active Max": "active_max",
    "Idle Std": "idle_std",
}

features = list(rf.feature_names_in_)
if features != list(dt.feature_names_in_):
    raise RuntimeError("Model feature orders do not match.")

if set(features) != set(mapping):
    raise RuntimeError("Feature mapping does not match model features.")

X = source[[mapping[name] for name in features]].copy()
X.columns = features
X = X.apply(pd.to_numeric, errors="coerce")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise RuntimeError("Feature matrix contains NaN or infinite values.")

X.to_csv(out_dir / "live_model_features.csv", index=False)

results = source[["src_ip", "dst_ip", "src_port", "dst_port", "protocol"]].copy()

for name, model in [
    ("random_forest", rf),
    ("decision_tree", dt),
]:
    pred = model.predict(X)
    results[f"{name}_prediction"] = encoder.inverse_transform(pred)

    if hasattr(model, "predict_proba"):
        results[f"{name}_confidence"] = model.predict_proba(X).max(axis=1)

results["validation_status"] = (
    "EXPERIMENTAL - CWE/CWR equivalence and live feature definitions unverified"
)

results.to_csv(out_dir / "tree_predictions.csv", index=False)

print("Flows scored:", len(results))
print("Features per flow:", len(features))
print("\nRandom Forest predictions:")
print(results["random_forest_prediction"].value_counts().to_string())
print("\nDecision Tree predictions:")
print(results["decision_tree_prediction"].value_counts().to_string())
print("\nSaved results to:", out_dir / "tree_predictions.csv")