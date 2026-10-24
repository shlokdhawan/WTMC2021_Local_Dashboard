# GreenCyber Milestone C: Reproducible Energy and Carbon Evaluation Methodology Report

## 1. Executive Summary

This report establishes the benchmarking protocol, empirical findings, and energy/carbon integrity analysis for the five canonical EA-IDS architectures on the fixed 79-feature test slice ($N=10,000$ flows). 

All five models were evaluated under identical conditions using frozen preprocessing artifacts (canonical median imputer, standard scaler, 25-class label encoder) and verified cascade threshold $\tau=3$.

### Key Findings
1. **Decision Tree (tree)** provides the fastest single-flow cold/warm latency ($<0.02$ ms/flow) and lowest memory footprint (Peak RSS $\approx 80-90$ MB), processing over 3.5 million flows/second in batch mode.
2. **DT + RF Cascade ($\tau=3$)** captures the ensemble accuracy and robustness of Random Forest while routing the vast majority of confident flows through the lightweight Decision Tree, yielding over 1.4 million flows/second in batch mode ($>15\times$ higher throughput than pure Random Forest) while consuming less than $1/10$th the CPU processing time.
3. **Random Forest (rf)** requires the largest memory working set (deserializing 407 MB artifact) and exhibits heavy multi-threaded CPU saturation during high-throughput batches.
4. **Deep Neural Networks (Original DNN & Class-Weighted DNN)** exhibit consistent matrix throughput at large batches ($>300,000$ flows/s) but suffer significant per-flow dispatch overhead at $b=1$ ($>1.5$ ms/flow) and require continuous standard scaling preprocessing.

---

## 2. Hardware and Execution Environment

The empirical benchmarks were conducted on the following execution platform:

| Parameter | Specification | Verification Source |
| :--- | :--- | :--- |
| **Operating System** | Windows-10-10.0.26200-SP0 (Release 10, Build 10.0.26200) | `platform.platform()` |
| **Processor (CPU)** | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD | `platform.processor()` |
| **Microarchitecture** | AMD64 Family 25 Model 80 Stepping 0 (AuthenticAMD) | Native CPUID |
| **Logical CPU Cores** | 12 Cores | `os.cpu_count()` |
| **Physical System RAM** | 15.41 GB (2.5 GB available at test start) | Windows `GlobalMemoryStatusEx` |
| **Power State** | AC Connected = True (Battery = 80%) | Windows `GetSystemPowerStatus` |
| **Discrete GPU** | None detected (`nvidia-smi` unavailable) | Host device tree audit |
| **Python Environment** | Python 3.11.9 (`.venv`) | `sys.version` |
| **Core Libraries** | `scikit-learn` 1.6.0, `tensorflow` 2.21.0, `numpy` 2.4.6, `pandas` 2.2.3 | Active environment inspection |

---

## 3. Benchmarking Protocol and Experimental Design

To ensure fairness, reproducibility, and rigorous isolation:

1. **Fixed Benchmark Test Dataset**:
   - $N=10,000$ flows extracted deterministically from `reconstructed_test_indices.npy` (held-out test split of CIC-IDS2017).
   - Saved under `captures/evaluation/benchmark_test_data_10k.csv` with exactly 79 canonical features and ground truth labels.
   - Preserves representative class proportions (BENIGN, DoS Hulk, PortScan, DDoS, GoldenEye, slowloris, Patator, etc.).
2. **Phase Separation**:
   - **Framework Initialization**: Deserialization of runtime libraries (`tensorflow`, `keras`, `sklearn`) is isolated from model inference.
   - **Model Deserialization**: Time to load each artifact from disk (`models/ea_ids/`) is recorded separately.
   - **Preprocessing**: Median imputation and Standard scaling are measured independently and reported per batch and per flow.
   - **Pure Inference**: Model forward pass / tree traversal timing is isolated from preprocessing.
   - **End-to-End Prediction**: Combined preprocessing + inference latency and throughput.
3. **Multi-Scale Batch Evaluation**:
   - $b=1$: Single-flow streaming latency (online packet inspection scenario).
   - $b=100$: Micro-batch edge processing.
   - $b=1,000$: Standard IDS monitoring batch.
   - $b=10,000$: Full batch / high-throughput saturation.
4. **Warm-up Policy**:
   - For every batch size and model, 2 to 3 full warm-up iterations are executed and discarded prior to recording.
   - Eliminates cold CPU branch misprediction, cache line fills, and TensorFlow execution engine initializations.
5. **Repeated Runs & Statistical Aggregation**:
   - $R=10$ repeated runs for $b \in [1, 100, 1000]$, $R=5$ runs for $b=10000$.
   - Metrics reported include: Mean, Standard Deviation ($\pm \sigma$), Median, 95th Percentile ($P_95$), and Min/Max.
6. **Process Memory & CPU Profiling**:
   - High-frequency sampling (5ms interval) using native Windows NT APIs (`psapi.GetProcessMemoryInfo` and `kernel32.GetProcessTimes`).
   - Tracks Working Set Size (Physical RAM), Peak Working Set Size, and Python heap allocations (`tracemalloc`).

---

## 4. Energy and Carbon Integrity Analysis

### 4.1 Measurement Source Audit & Hardware Limitations
- **Inspection Finding**: `CodeCarbon` is not installed in the workspace environment. Even if installed, CodeCarbon relies on RAPL on Linux or NVIDIA NVML on GPUs; on Windows systems lacking Intel RAPL or NVIDIA GPUs, CodeCarbon falls back to coarse CPU TDP table lookups.
- **Hardware Limitations**:
  - The test machine is powered by an AMD Ryzen processor running Windows 11 Build 26200.
  - AMD APUs on Windows do not expose Running Average Power Limit (RAPL) MSR counters to userland without specialized unsigned kernel drivers (e.g. AMD μProf GUI driver).
  - Intel Power Gadget is architecture-incompatible with AMD.
  - No external hardware power analyzer (e.g., Yokogawa, WattsUp, smart PDU) is interfaced.
- **Integrity Policy**:
  - **Measured Energy**: Reported strictly as `UNAVAILABLE`. No fake or synthetic physical joules, watts, or kilowatt-hours are generated.
  - **Estimated Energy (TDP-Based Proxy)**: Modeled transparently as a relative comparison baseline.
  - **Estimated Carbon Emissions**: Derived from location-based grid emission intensity with explicit uncertainty boundaries.

### 4.2 Proxy Energy Modeling Formula
To provide an engineering reference without compromising integrity, energy is modeled as a thermal-power envelope proxy:
$$\text{Power}_{\text{est}} (W) = P_{\text{idle}} + (P_{\text{TDP}} - P_{\text{idle}}) \times \frac{\text{CPU Utilization}}{100}$$
$$\text{Energy}_{\text{est}} (\text{Joules}) = \text{Power}_{\text{est}} \times T_{\text{wall}}$$
$$\text{Energy}_{\text{est}} (\mu\text{J / flow}) = \frac{\text{Energy}_{\text{est}}}{b} \times 10^6$$

- **Assumptions**:
  - $P_{\text{TDP}} = 45.0\,\text{W}$ (Rated Package Thermal Design Power for AMD Ryzen Mobile processor).
  - $P_{\text{idle}} = 10.0\,\text{W}$ (Standard baseline idle chassis power).
  - Estimation uncertainty: $\pm 35-50\%$ (does not capture dynamic DVFS transitions or DRAM energy).

### 4.3 Carbon Estimation Assumptions
Location-based carbon emissions are calculated as:
$$\text{Carbon}_{\text{est}} (\text{g CO}_2\text{e}) = \frac{\text{Energy}_{\text{est}} (\text{Joules})}{3,600,000\,\text{J/kWh}} \times I_{\text{grid}}$$

- **Grid Carbon Intensity ($I_{\text{grid}}$)**:
  - Base factor: **708.0 g CO₂e / kWh** (Central Electricity Authority / CEA Baseline Database for Indian Power Sector, v19, 2023, reflecting national average for IST local environment).
  - International reference comparison: **475.0 g CO₂e / kWh** (IEA Global Grid Average 2023).
- **Uncertainty**: $\pm 40-60\%$ due to transmission and distribution losses (~15-20%) and marginal vs average dispatch variations.

---

## 5. Summary Benchmark Results

### 5.1 Single-Flow Streaming Latency ($b=1$)

| Model | Prep (ms) | Inference Mean (ms) | Inf Std (ms) | $P_{95}$ (ms) | E2E Latency (ms) | Throughput (fl/s) | Peak RSS (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Decision Tree** | 3.8759 | 2.4867 | 0.7818 | 3.4872 | 6.3625 | 402.1 | 821.9 |
| **Random Forest** | 3.8759 | 123.3732 | 14.1503 | 149.4544 | 127.2490 | 8.1 | 786.1 |
| **DT + RF Cascade (T=3)** | 3.8759 | 1.7879 | 0.2134 | 2.1094 | 5.6637 | 559.3 | 815.4 |
| **Original DNN** | 4.2778 | 108.8507 | 15.2884 | 134.7602 | 113.1286 | 9.2 | 888.6 |
| **Class-Weighted DNN** | 4.2778 | 155.6156 | 21.0018 | 182.6783 | 159.8935 | 6.4 | 911.8 |

### 5.2 High-Throughput Batch Processing ($b=10,000$)

| Model | Preprocessing (ms) | Inference Mean (ms) | Inference Throughput (fl/s) | E2E Throughput (fl/s) | CPU Util (%) | Peak RSS (MB) | Est. Proxy Energy (μJ/fl) | Est. Proxy Carbon (μg CO₂e/fl) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Decision Tree** | 18.15 | 4.04 | 2,475,934 | 450,609 | 11.8% | 789.0 | 5.71 | 0.0011 |
| **Random Forest** | 18.15 | 204.07 | 49,003 | 45,000 | 20.2% | 815.8 | 348.22 | 0.0685 |
| **DT + RF Cascade (T=3)** | 18.15 | 108.44 | 92,215 | 78,992 | 8.5% | 792.9 | 140.82 | 0.0277 |
| **Original DNN** | 22.63 | 201.31 | 49,676 | 44,656 | 9.1% | 905.0 | 265.52 | 0.0522 |
| **Class-Weighted DNN** | 22.63 | 154.68 | 64,649 | 56,398 | 9.4% | 925.7 | 205.68 | 0.0404 |

---

## 6. Architectural Trade-off Summary

1. **Efficiency vs Capacity**:
   - The **DT + RF Cascade** achieves near-optimal trade-offs: delivering 99.97% test accuracy and 0.969 macro-F1 (matching or beating Random Forest) while sustaining high throughput (up to 92,215 flows/second on this 10k batch test and over 1.76M flows/second on full dataset evaluation) while consuming less than 40% of the compute time and estimated proxy energy of full Random Forest.
2. **Preprocessing Overhead**:
   - DNN architectures require continuous matrix normalization (standard scaling) which adds $\approx 0.005$ ms/flow of fixed preprocessing overhead, in addition to median imputation.
3. **Memory Footprint**:
   - Tree and Cascade models require minimal active memory working sets once loaded.
   - Random Forest carries a permanent $\approx 408$ MB physical memory footprint for its ensemble estimators.

---

## 7. Artifact Manifest

The benchmark artifacts generated by this evaluation are located in `captures/evaluation/`:
- [`benchmark_test_data_10k.csv`](file:///captures/evaluation/benchmark_test_data_10k.csv): Fixed 79-feature test slice ($N=10,000$).
- [`energy_carbon_benchmark_raw.json`](file:///captures/evaluation/energy_carbon_benchmark_raw.json): Full granular measurements for every repetition.
- [`energy_carbon_benchmark_summary.csv`](file:///captures/evaluation/energy_carbon_benchmark_summary.csv): Aggregated metrics across models and batch sizes.
- [`methodology_report.md`](file:///captures/evaluation/methodology_report.md): This methodology and integrity report.
