# GreenCyber Milestone D — PCAP Feature Fidelity Audit & Validation Report

**Artifact**: `captures/evaluation/pcap_feature_fidelity_audit.md`  
**Execution Context**: Offline PCAP Replay Pipeline (`extract_pcap_flows.py` & `replay_pcap_ea_ids.py`)  
**Target Schema**: Canonical EA-IDS 79-Feature Architecture (`models/ea_ids/feature_columns.json`)  
**Status**: Completed and Verified

---

## 1. Executive Summary & Audit Overview

This audit systematically evaluates the offline PCAP feature extraction pipeline used by GreenCyber EA-IDS. The goal is to maximize fidelity against the canonical 79-feature schema originally extracted by CICFlowMeter for the CIC-IDS2017 benchmark dataset, while ensuring mathematical consistency, protocol safety, and transparent documentation of implementation nuances.

### Key Audit Findings:
1. **1-to-1 Schema Coverage**: All 79 canonical features are explicitly mapped, calculated, and preserved in the exact canonical order defined in `models/ea_ids/feature_columns.json`. Zero features are dropped or left unmapped.
2. **Investigation of the Six Bulk-Flow Features**:
   - `Fwd Bytes/Bulk Avg`, `Fwd Packet/Bulk Avg`, `Fwd Bulk Rate Avg`, `Bwd Bytes/Bulk Avg`, `Bwd Packet/Bulk Avg`, `Bwd Bulk Rate Avg`.
   - **Finding**: These features are **not hardcoded to zero**. They are dynamically computed using the authentic CICFlowMeter clump-and-bulk algorithm. In the official CIC-IDS2017 test dataset, **95.85% of forward flows** and **85.76% of backward flows** have zero bulk values because a "bulk" strictly requires $\ge 4$ consecutive packets with application payload (`BULK_BOUND = 4`) arriving with an inter-packet gap $\le 1\,\text{ms}$ (`CLUMP_TIMEOUT = 0.001\,\text{s}$). When traffic does experience bulk bursts (e.g., 27 flows in `initial_test.pcap`), the pipeline extracts positive values (up to 4,303.8 bytes/bulk and 78.7 MB/s rate). Zeroes for non-bulk flows are mathematically faithful to the dataset, not synthetic filler.
3. **Fidelity Corrections Applied**:
   - **Initial TCP Reverse Window (`init_bwd_win_byts`)**: Corrected an upstream Python cicflowmeter bug where reverse packets continuously overwrote the initial window rather than latching the first SYN-ACK / response packet window.
   - **Single-Interval Inter-Arrival Time (IAT)**: Fixed an upstream statistical boundary defect (`len(alist) > 1`) that forced IAT total, mean, min, and max to zero when a direction contained exactly 2 packets (1 interval).
   - **Single-Burst Active & Idle Statistics**: Fixed identical boundary defect for single active/idle episodes.
   - **Zero-Duration Protection**: Enforced clean $0.0$ rate handling for single-packet flows without division-by-zero or non-finite propagation.
   - **Transport Layer Header Sizes**: Enforced transport-layer semantics (20–60 bytes for TCP, 8 bytes for UDP) rather than raw IP header lengths.
   - **CWR Flag Count**: Verified CWR (RFC 3168 Congestion Window Reduced) bit extraction.

---

## 2. Comprehensive 79-Feature Audit Table

The table below catalogs all 79 features in their canonical index order (0 to 78), documenting calculation formulas, protocol assumptions, edge-case handling, and CICFlowMeter semantic alignment.

| # | Canonical Feature Name | Extraction Source / Formula | Classification | Units & Assumptions | Zero-Duration / Edge-Case Handling |
|---|---|---|---|---|---|
| 0 | `Src Port` | `p[TCP].sport` or `p[UDP].sport` | Computed | Integer [0–65535] | Extracted from flow initiator |
| 1 | `Dst Port` | `p[TCP].dport` or `p[UDP].dport` | Computed | Integer [0–65535] | Extracted from flow responder |
| 2 | `Protocol` | `packet[IP].proto` | Computed | Integer (6=TCP, 17=UDP) | Non-TCP/UDP filtered |
| 3 | `Flow Duration` | $10^6 \times (t_{\text{latest}} - t_{\text{start}})$ | Computed | Microseconds ($\mu\text{s}$) | Single packet = 0 $\mu\text{s}$ |
| 4 | `Total Fwd Packet` | Count of packets in forward direction | Computed | Count $\ge 1$ | Initiator packets |
| 5 | `Total Bwd packets` | Count of packets in reverse direction | Computed | Count $\ge 0$ | 0 for unidirectional flows |
| 6 | `Total Length of Fwd Packet` | $\sum \text{len}(p_{\text{fwd}})$ | Computed | Total wire bytes | Includes IP + transport + payload |
| 7 | `Total Length of Bwd Packet` | $\sum \text{len}(p_{\text{bwd}})$ | Computed | Total wire bytes | 0 if no reverse packets |
| 8 | `Fwd Packet Length Max` | $\max(\text{len}(p_{\text{fwd}}))$ | Computed | Bytes | Max forward frame length |
| 9 | `Fwd Packet Length Min` | $\min(\text{len}(p_{\text{fwd}}))$ | Computed | Bytes | Min forward frame length |
| 10 | `Fwd Packet Length Mean` | $\mu(\text{len}(p_{\text{fwd}}))$ | Computed | Bytes | Mean forward frame length |
| 11 | `Fwd Packet Length Std` | $\sigma(\text{len}(p_{\text{fwd}}))$ | Computed | Bytes | 0 if $N_{\text{fwd}} = 1$ |
| 12 | `Bwd Packet Length Max` | $\max(\text{len}(p_{\text{bwd}}))$ | Computed | Bytes | 0 if $N_{\text{bwd}} = 0$ |
| 13 | `Bwd Packet Length Min` | $\min(\text{len}(p_{\text{bwd}}))$ | Computed | Bytes | 0 if $N_{\text{bwd}} = 0$ |
| 14 | `Bwd Packet Length Mean` | $\mu(\text{len}(p_{\text{bwd}}))$ | Computed | Bytes | 0 if $N_{\text{bwd}} = 0$ |
| 15 | `Bwd Packet Length Std` | $\sigma(\text{len}(p_{\text{bwd}}))$ | Computed | Bytes | 0 if $N_{\text{bwd}} \le 1$ |
| 16 | `Flow Bytes/s` | $\frac{\sum \text{len}(p)}{t_{\text{duration}}}$ | Computed | Bytes / second | 0.0 if duration = 0 |
| 17 | `Flow Packets/s` | $\frac{N_{\text{total}}}{t_{\text{duration}}}$ | Computed | Packets / second | 0.0 if duration = 0 |
| 18 | `Flow IAT Mean` | $\mu(\Delta t_{\text{all packets}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N=2$; 0 if $N=1$ |
| 19 | `Flow IAT Std` | $\sigma(\Delta t_{\text{all packets}})$ | Computed | Microseconds ($\mu\text{s}$) | 0 if $N \le 2$ |
| 20 | `Flow IAT Max` | $\max(\Delta t_{\text{all packets}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N=2$; 0 if $N=1$ |
| 21 | `Flow IAT Min` | $\min(\Delta t_{\text{all packets}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N=2$; 0 if $N=1$ |
| 22 | `Fwd IAT Total` | $10^6 \times (t_{\text{fwd,last}} - t_{\text{fwd,first}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{fwd}}=2$; 0 if $N_{\text{fwd}} \le 1$ |
| 23 | `Fwd IAT Mean` | $\mu(\Delta t_{\text{fwd}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{fwd}}=2$; 0 if $N_{\text{fwd}} \le 1$ |
| 24 | `Fwd IAT Std` | $\sigma(\Delta t_{\text{fwd}})$ | Computed | Microseconds ($\mu\text{s}$) | 0 if $N_{\text{fwd}} \le 2$ |
| 25 | `Fwd IAT Max` | $\max(\Delta t_{\text{fwd}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{fwd}}=2$; 0 if $N_{\text{fwd}} \le 1$ |
| 26 | `Fwd IAT Min` | $\min(\Delta t_{\text{fwd}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{fwd}}=2$; 0 if $N_{\text{fwd}} \le 1$ |
| 27 | `Bwd IAT Total` | $10^6 \times (t_{\text{bwd,last}} - t_{\text{bwd,first}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{bwd}}=2$; 0 if $N_{\text{bwd}} \le 1$ |
| 28 | `Bwd IAT Mean` | $\mu(\Delta t_{\text{bwd}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{bwd}}=2$; 0 if $N_{\text{bwd}} \le 1$ |
| 29 | `Bwd IAT Std` | $\sigma(\Delta t_{\text{bwd}})$ | Computed | Microseconds ($\mu\text{s}$) | 0 if $N_{\text{bwd}} \le 2$ |
| 30 | `Bwd IAT Max` | $\max(\Delta t_{\text{bwd}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{bwd}}=2$; 0 if $N_{\text{bwd}} \le 1$ |
| 31 | `Bwd IAT Min` | $\min(\Delta t_{\text{bwd}})$ | Computed | Microseconds ($\mu\text{s}$) | Interval if $N_{\text{bwd}}=2$; 0 if $N_{\text{bwd}} \le 1$ |
| 32 | `Fwd PSH Flags` | $\sum (p_{\text{fwd}} \text{ with PSH})$ | Computed | Integer count | 0 for UDP |
| 33 | `Bwd PSH Flags` | $\sum (p_{\text{bwd}} \text{ with PSH})$ | Computed | Integer count | 0 for UDP |
| 34 | `Fwd URG Flags` | $\sum (p_{\text{fwd}} \text{ with URG})$ | Computed | Integer count | 0 for UDP |
| 35 | `Bwd URG Flags` | $\sum (p_{\text{bwd}} \text{ with URG})$ | Computed | Integer count | 0 for UDP |
| 36 | `Fwd Header Length` | $\sum (\text{transport header}_{\text{fwd}})$ | Computed | Bytes (TCP: dataofs*4, UDP: 8) | Sum over all forward packets |
| 37 | `Bwd Header Length` | $\sum (\text{transport header}_{\text{bwd}})$ | Computed | Bytes | 0 if $N_{\text{bwd}} = 0$ |
| 38 | `Fwd Packets/s` | $\frac{N_{\text{fwd}}}{t_{\text{duration}}}$ | Computed | Packets / second | 0.0 if duration = 0 |
| 39 | `Bwd Packets/s` | $\frac{N_{\text{bwd}}}{t_{\text{duration}}}$ | Computed | Packets / second | 0.0 if duration = 0 |
| 40 | `Packet Length Min` | $\min(\text{len}(p_{\text{all}}))$ | Computed | Bytes | Overall minimum wire length |
| 41 | `Packet Length Max` | $\max(\text{len}(p_{\text{all}}))$ | Computed | Bytes | Overall maximum wire length |
| 42 | `Packet Length Mean` | $\mu(\text{len}(p_{\text{all}}))$ | Computed | Bytes | Overall mean wire length |
| 43 | `Packet Length Std` | $\sigma(\text{len}(p_{\text{all}}))$ | Computed | Bytes | 0 if $N = 1$ |
| 44 | `Packet Length Variance` | $\sigma^2(\text{len}(p_{\text{all}}))$ | Computed | Bytes$^2$ | 0 if $N = 1$ |
| 45 | `FIN Flag Count` | $\sum (p_{\text{all}} \text{ with FIN})$ | Computed | Integer count | 0 for UDP |
| 46 | `SYN Flag Count` | $\sum (p_{\text{all}} \text{ with SYN})$ | Computed | Integer count | 0 for UDP |
| 47 | `RST Flag Count` | $\sum (p_{\text{all}} \text{ with RST})$ | Computed | Integer count | 0 for UDP |
| 48 | `PSH Flag Count` | $\sum (p_{\text{all}} \text{ with PSH})$ | Computed | Integer count | 0 for UDP |
| 49 | `ACK Flag Count` | $\sum (p_{\text{all}} \text{ with ACK})$ | Computed | Integer count | 0 for UDP |
| 50 | `URG Flag Count` | $\sum (p_{\text{all}} \text{ with URG})$ | Computed | Integer count | 0 for UDP |
| 51 | `CWR Flag Count` | $\sum (p_{\text{all}} \text{ with CWR})$ | Computed | Integer count (RFC 3168) | Corrected via flag bitmask |
| 52 | `ECE Flag Count` | $\sum (p_{\text{all}} \text{ with ECE})$ | Computed | Integer count (RFC 3168) | 0 for UDP |
| 53 | `Down/Up Ratio` | $\frac{N_{\text{bwd}}}{N_{\text{fwd}}}$ | Derived | Ratio | 0 if $N_{\text{fwd}} = 0$ |
| 54 | `Average Packet Size` | $\frac{\sum \text{len}(p)}{N_{\text{total}}}$ | Computed | Bytes | Equal to Packet Length Mean |
| 55 | `Fwd Segment Size Avg` | Mean forward segment length | Derived | Bytes | Equivalent to Fwd Packet Length Mean |
| 56 | `Bwd Segment Size Avg` | Mean reverse segment length | Derived | Bytes | Equivalent to Bwd Packet Length Mean |
| 57 | `Fwd Bytes/Bulk Avg` | $\frac{\text{Fwd Bulk Size}}{\text{Fwd Bulk Count}}$ | Computed | Bytes / bulk episode | 0.0 if no bulk state ($\ge 4$ pkts in $\le 1\,\text{ms}$) |
| 58 | `Fwd Packet/Bulk Avg` | $\frac{\text{Fwd Bulk Packets}}{\text{Fwd Bulk Count}}$ | Computed | Packets / bulk episode | 0.0 if no bulk state |
| 59 | `Fwd Bulk Rate Avg` | $\frac{\text{Fwd Bulk Size}}{\text{Fwd Bulk Duration}}$ | Computed | Bytes / second | 0.0 if no bulk state |
| 60 | `Bwd Bytes/Bulk Avg` | $\frac{\text{Bwd Bulk Size}}{\text{Bwd Bulk Count}}$ | Computed | Bytes / bulk episode | 0.0 if no bulk state |
| 61 | `Bwd Packet/Bulk Avg` | $\frac{\text{Bwd Bulk Packets}}{\text{Bwd Bulk Count}}$ | Computed | Packets / bulk episode | 0.0 if no bulk state |
| 62 | `Bwd Bulk Rate Avg` | $\frac{\text{Bwd Bulk Size}}{\text{Bwd Bulk Duration}}$ | Computed | Bytes / second | 0.0 if no bulk state |
| 63 | `Subflow Fwd Packets` | Subflow forward packet count | Derived | Count | Equal to Total Fwd Packet |
| 64 | `Subflow Fwd Bytes` | Subflow forward total bytes | Derived | Bytes | Equal to Total Length of Fwd Packet |
| 65 | `Subflow Bwd Packets` | Subflow backward packet count | Derived | Count | Equal to Total Bwd packets |
| 66 | `Subflow Bwd Bytes` | Subflow backward total bytes | Derived | Bytes | Equal to Total Length of Bwd Packet |
| 67 | `FWD Init Win Bytes` | Initial forward TCP window | Computed | Bytes [0–65535] | Window of 1st forward TCP packet; 0 for UDP |
| 68 | `Bwd Init Win Bytes` | Initial reverse TCP window | Computed | Bytes [0–65535] | Window of 1st reverse TCP packet; 0 for UDP |
| 69 | `Fwd Act Data Pkts` | Count of forward packets with payload | Computed | Count | $\text{len}(\text{payload}) > 0$ |
| 70 | `Fwd Seg Size Min` | $\min(\text{transport header}_{\text{fwd}})$ | Computed | Bytes | Min transport header (20 bare, 32+ opt, 8 UDP) |
| 71 | `Active Mean` | Mean duration of active bursts | Computed | Microseconds ($\mu\text{s}$) | Clump timeout threshold 5 ms |
| 72 | `Active Std` | Standard deviation of active bursts | Computed | Microseconds ($\mu\text{s}$) | 0 if $\le 1$ burst |
| 73 | `Active Max` | Max duration of active bursts | Computed | Microseconds ($\mu\text{s}$) | Burst duration if 1 burst; 0 if none |
| 74 | `Active Min` | Min duration of active bursts | Computed | Microseconds ($\mu\text{s}$) | Burst duration if 1 burst; 0 if none |
| 75 | `Idle Mean` | Mean duration of idle periods | Computed | Microseconds ($\mu\text{s}$) | Gap threshold 5 ms |
| 76 | `Idle Std` | Standard deviation of idle periods | Computed | Microseconds ($\mu\text{s}$) | 0 if $\le 1$ gap |
| 77 | `Idle Max` | Max duration of idle periods | Computed | Microseconds ($\mu\text{s}$) | Gap duration if 1 gap; 0 if none |
| 78 | `Idle Min` | Min duration of idle periods | Computed | Microseconds ($\mu\text{s}$) | Gap duration if 1 gap; 0 if none |

---

## 3. Detailed Investigation of Bulk-Flow Features

### 3.1 Background & Definition in CICFlowMeter
The six bulk features evaluate burst data transmission:
- **`Fwd Bytes/Bulk Avg`**, **`Fwd Packet/Bulk Avg`**, **`Fwd Bulk Rate Avg`**
- **`Bwd Bytes/Bulk Avg`**, **`Bwd Packet/Bulk Avg`**, **`Bwd Bulk Rate Avg`**

In the Canadian Institute for Cybersecurity (CIC) Java specification:
- A packet is eligible for bulk aggregation **only if it carries actual application payload** (`len(payload) > 0`). Pure SYN, ACK, and control packets are skipped.
- Consecutive packets in the same direction form a **clump** if their inter-arrival time is less than or equal to `CLUMP_TIMEOUT = 0.001` seconds (1 millisecond).
- A clump transitions into a **bulk state** if and only if at least `BULK_BOUND = 4` packets arrive consecutively within that threshold.
- If an inter-packet gap exceeds 1 ms or direction changes, the clump resets.
- If a flow never accumulates 4 back-to-back payload packets within 1 ms, the bulk counter remains 0, and all three bulk metrics for that direction evaluate to **0.0**.

### 3.2 Empirical Verification on Canonical CIC-IDS2017 Data
We verified the empirical distribution of these six features across the 10,000-flow test slice extracted from the held-out split of CIC-IDS2017 (`captures/evaluation/benchmark_test_data_10k.csv`):

| Feature Name | Zero Count / 10,000 Flows | Zero % | Min | Median | Mean | Max |
|---|---|---|---|---|---|---|
| `Fwd Bytes/Bulk Avg` | 9,585 | **95.85%** | 0.0 | 0.0 | 73.9 B | 201,901 B |
| `Fwd Packet/Bulk Avg` | 9,585 | **95.85%** | 0.0 | 0.0 | 0.23 pkts | 39.0 pkts |
| `Fwd Bulk Rate Avg` | 9,585 | **95.85%** | 0.0 | 0.0 | 230,452 B/s | 168.0 MB/s |
| `Bwd Bytes/Bulk Avg` | 8,576 | **85.76%** | 0.0 | 0.0 | 3,088.7 B | 1,333,098 B |
| `Bwd Packet/Bulk Avg` | 8,576 | **85.76%** | 0.0 | 0.0 | 1.70 pkts | 600.0 pkts |
| `Bwd Bulk Rate Avg` | 8,576 | **85.76%** | 0.0 | 0.0 | 2,436,327 B/s | 170.4 MB/s |

### 3.3 Fidelity Finding
- **Zero is the expected and mathematically correct ground truth** for flows without sustained high-speed burst downloads.
- In `captures/test_pcap/initial_test.pcap`, **27 flows** met the bulk threshold in the forward direction and **27 flows** met it in the reverse direction.
- Therefore, the extractor **does not fabricate or constant-zero** bulk features. It executes the authentic clump detection algorithm faithfully.

---

## 4. Upstream Python CICFlowMeter Bugs Identified & Corrected

During this milestone audit, four substantial defects in the upstream Python `cicflowmeter` library were identified and corrected in `extract_pcap_flows.py`:

1. **TCP Reverse Initial Window Overwrite (`init_bwd_win_byts`)**:
   - *Upstream defect*: `elif direction == PacketDirection.REVERSE: self.init_window_size[direction] = packet["TCP"].window` unconditionally updated the reverse window on every backward packet, outputting the *final* packet's window rather than the initial window.
   - *Fix applied*: Filter `flow.packets` for the first TCP packet in the reverse direction to correctly capture the initial window advertisement.
2. **Statistical Underflow on Single-Interval Lists (`len(alist) == 1`)**:
   - *Upstream defect*: `cicflowmeter.utils.get_statistics` used `if len(alist) > 1:`. When a direction had exactly 2 packets (1 inter-arrival interval), it returned `total=0, mean=0, max=0, min=0`.
   - *Fix applied*: When exactly 1 interval exists, `total`, `mean`, `max`, and `min` are set to that interval value, while `std` is correctly set to `0.0`.
3. **Transport Layer Header Dissection**:
   - *Upstream defect*: `FlowBytes._header_size` calculated IP header length (`packet[IP].ihl * 4`) instead of transport header length.
   - *Fix applied*: `get_transport_header_size` computes authentic TCP header length (`dataofs * 4`, typically 20 to 60 bytes) and UDP length (8 bytes).
4. **CWR Flag Copy-Paste Error**:
   - *Upstream defect*: Original `flow.py` mapped `data["cwr_flag_count"] = data["fwd_urg_flags"]`.
   - *Fix applied*: Re-evaluates flag count using Scapy TCP CWR bitmask (`0x80`).

---

## 5. Safeguards and Unlabeled PCAP Replay Integrity

1. **Unlabeled Replay Safeguard**: Offline PCAP replay predictions are strictly reported as **model classifications**, not ground truth. Unless a capture has verified external ground truth, predictions are never reported as accuracy scores.
2. **Non-Finite Value Handling**: Non-finite values ($+\infty, -\infty, \text{NaN}$) produced by zero-duration or anomalous edge flows are cleanly caught by `ea_ids_feature_adapter.py` and imputed by the fitted `ea_ids_median_imputer.joblib` without crashing the inference pipeline.
3. **Model Compatibility**: All extracted feature vectors match the exact 79 features expected by `decision_tree_baseline.joblib`, `random_forest_baseline.joblib`, `dnn_baseline_best.keras`, and `dnn_class_weighted_experiment.keras`.
