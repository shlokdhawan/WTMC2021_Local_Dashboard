import joblib
import pandas as pd
from pathlib import Path

root = Path.home() / "Downloads" / "results"
X, y = joblib.load(root / "train_v2_split.pkl")
flows = pd.read_csv(
    Path.cwd() / "captures" / "test_pcap" / "flows_extracted.csv"
)

pairs = {
    "Protocol": "protocol",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Variance": "pkt_len_var",
    "CWE Flag Count": "cwr_flag_count",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Active Mean": "active_mean",
    "Idle Std": "idle_std",
}

for train_col, flow_col in pairs.items():
    a = pd.to_numeric(X[train_col], errors="coerce").dropna()
    b = pd.to_numeric(flows[flow_col], errors="coerce").dropna()
    print(f"\n{train_col}  <->  {flow_col}")
    print(f"  Training min/median/max: {a.min():.4g} / {a.median():.4g} / {a.max():.4g}")
    print(f"  Capture  min/median/max: {b.min():.4g} / {b.median():.4g} / {b.max():.4g}")
