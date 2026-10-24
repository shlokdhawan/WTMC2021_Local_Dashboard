# GreenCyber EA-IDS Phase 3 Verification Report

## 1. Overview & Verification Objectives
Phase 3 verified the integration of all five EA-IDS classification modes into the WTMC2021 platform, audited the evaluation methodology, and performed sanity and smoke testing across the dashboard and automated test suites.

---

## 2. Page & Feature Integrity
- **Legacy Pages Preserved**:
  1. `🏠 Overview` (54-feature Phase 4 baseline metrics)
  2. `📊 Per-Class Evaluation` (Historical per-class table and interactive confusion matrix)
  3. `🔍 Predict from CSV` (Legacy 54-feature Random Forest flow scoring)
  4. `🛰️ Live Traffic Predictions` (Live capture monitoring interface)
- **EA-IDS Page**:
  5. `⚡ EA-IDS Traffic Detection` (Supports PCAP extraction and CSV ingestion across all 5 EA-IDS models: Decision Tree, Random Forest, DT + RF Cascade, Original DNN, and Class-Weighted DNN).
- **Feature Schema**: Strictly enforces the canonical 79 network flow features (`feature_columns.json`) and 25 output classes via `ea_ids_label_encoder.joblib`.
- **Display Integrity**: The UI displays actual model outputs (`predicted_label`, `batch_inference_seconds`, `per_flow_latency_ms`). Cascade-specific attributes (`leaf_support`, `routed_to_random_forest`, `initial_tree_label`) are conditionally rendered only when Tree or Cascade modes are selected, preventing fabricated telemetry.

---

## 3. Detailed Timing Boundary Audit

### A. The Cascade Test Duration Explanation
- In the full test evaluation ($N=314,651$), the **DT + RF Cascade ($T=3$)** completed in **0.18 seconds** (throughput: $1.76\times 10^6$ flows/sec), compared to **3.28 seconds** for standalone Random Forest ($9.59\times 10^4$ flows/sec).
- **Explanation**: 
  - The Decision Tree scores all 314,651 samples in **0.08 seconds**.
  - At the validation-optimal threshold $T=3$, only **0.09% of flows** (283 out of 314,651) triggered `leaf_support <= 3`.
  - Random Forest was invoked exclusively on those 283 flows ($X[\text{routed}]$), which required merely **0.035 seconds**.
  - Total duration = $0.08\,\text{s} + 0.035\,\text{s} + \text{overhead} = 0.18\,\text{s}$.
  - Standalone Random Forest, by contrast, had to evaluate 150 trees across all 314,651 flows ($47.2$ million decision trees), requiring 3.28s.
  - The cascade achieves an $18.2\times$ speedup over Random Forest with superior Macro-F1.

### B. Random Forest Cold vs. Warm Latency
- In single-flow testing ($N=1$):
  - Cold latency: **29.35 ms**
  - Warm latency: **29.18 ms $\pm 1.61$ ms**
- **Explanation**:
  - `RandomForestClassifier.predict()` for $N=1$ evaluates 150 pre-deserialized decision trees in Cython without JIT compilation. Hence, cold and warm executions are statistically equivalent.
  - When batch size increases to $N=10,000$, multi-threaded parallelization (`n_jobs=-1`) drives latency down to **0.0104 ms/flow** ($95,943$ flows/s).
  - Single-flow latency reflects thread-dispatch and sequential traversal overhead for a single item.

### C. Framework Initialization vs. Model Loading
- Framework initialization (TensorFlow import and oneDNN CPU capability binding): **4.76 seconds**.
- Pure model deserialization:
  - Decision Tree: **0.0294 s**
  - Random Forest: **0.6899 s**
  - Original DNN: **0.1971 s**
  - Class-Weighted DNN: **0.1029 s**
- Isolating framework startup ensures that reported loading times reflect actual model footprint and deserialization cost rather than Python library import time.

---

## 4. Test Suite & Smoke Test Results
- **Automated Pytest Suite**:
  - Command: `.\.venv\Scripts\pytest.exe tests/ -v`
  - Results: **130 passed, 0 failed, 0 skipped** (including all 23 EA-IDS pipeline and DNN tests).
- **Dashboard Smoke Test**:
  - Running Streamlit service: `http://localhost:8501`
  - HTTP Status: **200 OK**
  - Background process active and responsive.

---

## 5. Remaining Limitations
1. **Reconstructed Benchmark**: All reported metrics represent the reproducible benchmark ($N=314,651$ test samples) derived from removing exact duplicates ($2,100,814 \rightarrow 2,097,671$), not an exact historical artifact match.
2. **Rare-Class Support**: Several minority attack types have tiny test support (`SSH-Patator - Attempted`: 1; `Heartbleed`: 2; `Infiltration - Attempted`: 2; `Web Attack - Sql Injection`: 2). A single false negative dramatically impacts individual class recall for these attacks.
3. **Hardware Acceleration**: TensorFlow GPU acceleration is not available on native Windows for TF $\ge 2.11$; all DNN inference ran on CPU using AVX/FMA and oneDNN instructions.
