"""
live_capture_manager.py
=======================
Controller module for GreenCyber Milestone E1 (Single-Shot Prototype)
and Milestone E2 (Continuous Live Detection & Five-Model Environmental Comparison).

Strict Safeguards & Scientific Integrity:
1. PASSIVE ONLY:
   - Live packet capture is strictly passive listen-only.
   - NEVER scans networks, injects or alters packets, or probes hosts.
2. EXPLICIT INTERFACE SELECTION:
   - An interface must be explicitly selected by the user.
   - Zero silent fallback or automatic heuristic selection.
3. PREVENT DUPLICATE WORKERS:
   - Process guard ensures only one capture worker runs at a time.
4. PRIVACY & RESOURCE BOUNDS:
   - Raw PCAP storage avoided; raw payloads are NOT persisted or logged.
   - Bounded flow buffer with backpressure eviction prevents memory exhaustion.
   - Extracted ephemeral cycle flows are deleted immediately upon inference.
5. CLEANUP & SHUTDOWN:
   - Cleanly terminates worker subprocesses, flushes state, and releases network handles.
6. CONTINUOUS DETECTION & FIVE-MODEL COMPARISON (Milestone E2):
   - Target 15-second inference cycle cadence with lag and delay tracking.
   - Primary Detector default: DT + RF Cascade with threshold tau=3 (canonical EA-IDS).
   - Primary model selector permits switching to any of the 5 canonical models.
   - Optional Five-Model Comparison evaluates identical batch rows side-by-side with
     proper preprocessing: unscaled for tree models, scaled for DNNs.
   - Evaluates prediction agreement and disagreement across models.
   - Incomplete comparison cycles are honestly marked and reported.
7. GREENCYBER ENERGY & CARBON INTEGRITY:
   - Collects latency, throughput, process CPU time/utilization, and working set memory.
   - Physical hardware energy is marked strictly as UNAVAILABLE.
   - Modeled thermal proxy energy and carbon emissions use Milestone C disclosed TDP assumptions
     (P_idle = 10.0 W, P_TDP = 45.0 W, I_grid = 708.0 g CO2e/kWh) and are clearly marked as estimates.
   - Unlabeled predictions are explicitly disclaimed as model classifications, never verified ground truth.
"""

import ctypes
from ctypes import wintypes
import csv
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from helpers import validate_ea_ids_input
from ea_ids_pipeline import EAIDSPipeline


class CaptureState(str, Enum):
    INACTIVE = "INACTIVE"
    CAPTURING = "CAPTURING"
    STOPPED = "STOPPED"
    EXTRACTING = "EXTRACTING"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


# Milestone C Disclosed Proxy Modeling Constants
IDLE_WATTS = 10.0
TDP_WATTS = 45.0
GRID_CARBON_INTENSITY_G_PER_KWH = 708.0


def compute_proxy_energy_carbon(
    inference_seconds: float,
    cpu_utilization_pct: float,
    flow_count: int,
) -> Dict[str, Any]:
    """Compute proxy energy and carbon estimates according to Milestone C methodology."""
    if flow_count <= 0 or inference_seconds <= 0:
        return {
            "modeled_power_w": IDLE_WATTS,
            "modeled_energy_joules": 0.0,
            "modeled_energy_uj_per_flow": 0.0,
            "modeled_carbon_g_co2e": 0.0,
            "modeled_carbon_ug_co2e_per_flow": 0.0,
            "energy_measured_status": "UNAVAILABLE",
            "energy_measured_source": "None (No physical hardware energy counter, RAPL MSR, or NVML present)",
            "grid_carbon_intensity_g_per_kwh": GRID_CARBON_INTENSITY_G_PER_KWH,
            "is_proxy_estimate": True,
        }

    clamped_cpu = min(max(cpu_utilization_pct, 0.0), 100.0)
    modeled_power_w = IDLE_WATTS + (TDP_WATTS - IDLE_WATTS) * (clamped_cpu / 100.0)
    modeled_energy_j = modeled_power_w * inference_seconds
    modeled_energy_uj_per_flow = (modeled_energy_j / flow_count) * 1e6
    modeled_kwh = modeled_energy_j / 3.6e6
    modeled_carbon_g = modeled_kwh * GRID_CARBON_INTENSITY_G_PER_KWH
    modeled_carbon_ug_per_flow = (modeled_carbon_g / flow_count) * 1e6

    return {
        "modeled_power_w": modeled_power_w,
        "modeled_energy_joules": modeled_energy_j,
        "modeled_energy_uj_per_flow": modeled_energy_uj_per_flow,
        "modeled_carbon_g_co2e": modeled_carbon_g,
        "modeled_carbon_ug_co2e_per_flow": modeled_carbon_ug_per_flow,
        "energy_measured_status": "UNAVAILABLE",
        "energy_measured_source": "None (No physical hardware energy counter, RAPL MSR, or NVML present)",
        "grid_carbon_intensity_g_per_kwh": GRID_CARBON_INTENSITY_G_PER_KWH,
        "is_proxy_estimate": True,
    }


class WindowsProcessResourceMonitor:
    """Process-level memory and CPU monitor using Windows NT kernel32 and psapi via ctypes."""

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class FILETIME(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        ]

    def __init__(self):
        self.is_windows = sys.platform.startswith("win")
        self.num_cores = os.cpu_count() or 1
        if self.is_windows:
            try:
                self.kernel32 = ctypes.windll.kernel32
                self.psapi = ctypes.windll.psapi
                self.process_handle = self.kernel32.GetCurrentProcess()
            except Exception:
                self.is_windows = False

    def get_memory_info(self) -> Dict[str, float]:
        if not self.is_windows:
            return {"working_set_bytes": 0.0, "peak_working_set_bytes": 0.0}
        try:
            pmc = self.PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(self.PROCESS_MEMORY_COUNTERS_EX)
            if self.psapi.GetProcessMemoryInfo(self.process_handle, ctypes.byref(pmc), pmc.cb):
                return {
                    "working_set_bytes": float(pmc.WorkingSetSize),
                    "peak_working_set_bytes": float(pmc.PeakWorkingSetSize),
                }
        except Exception:
            pass
        return {"working_set_bytes": 0.0, "peak_working_set_bytes": 0.0}

    def get_cpu_times(self) -> Tuple[float, float]:
        if not self.is_windows:
            return 0.0, time.process_time()
        try:
            ct, et, kt, ut = self.FILETIME(), self.FILETIME(), self.FILETIME(), self.FILETIME()
            if self.kernel32.GetProcessTimes(
                self.process_handle,
                ctypes.byref(ct),
                ctypes.byref(et),
                ctypes.byref(kt),
                ctypes.byref(ut),
            ):
                k_sec = ((kt.dwHighDateTime << 32) + kt.dwLowDateTime) / 1e7
                u_sec = ((ut.dwHighDateTime << 32) + ut.dwLowDateTime) / 1e7
                return k_sec, u_sec
        except Exception:
            pass
        return 0.0, time.process_time()


@dataclass
class LiveCaptureSession:
    """State tracking object for an active, continuous, or completed live capture session."""
    state: CaptureState = CaptureState.INACTIVE
    selected_interface: Optional[str] = None
    interface_name: Optional[str] = None
    duration_limit: float = 10.0
    packet_limit: int = 100
    start_time: float = 0.0
    elapsed_seconds: float = 0.0
    packets_captured: int = 0
    flows_extracted: int = 0
    flows_accepted: int = 0
    flows_rejected: int = 0
    missing_feature_counts: Dict[str, int] = field(default_factory=dict)
    non_finite_feature_counts: Dict[str, int] = field(default_factory=dict)
    error_message: Optional[str] = None
    extracted_df: Optional[pd.DataFrame] = None
    temp_dir: Optional[Path] = None
    temp_pcap: Optional[Path] = None
    status_file: Optional[Path] = None
    process: Optional[subprocess.Popen] = None
    pid: Optional[int] = None

    # Milestone E2 Continuous Monitoring Fields
    is_continuous: bool = False
    target_cycle_interval: float = 15.0
    primary_detector: str = "cascade"  # "cascade", "tree", "rf", "dnn", "dnn_weighted"
    cascade_threshold: int = 3
    comparison_mode: bool = False
    session_id: str = ""
    current_cycle_id: int = 0
    last_cycle_time: float = 0.0
    last_processing_duration: float = 0.0
    processing_lag: float = 0.0
    delayed_cycles_count: int = 0
    skipped_cycles_count: int = 0
    incomplete_cycles_count: int = 0
    buffer_size_active: int = 0
    dropped_flows_total: int = 0
    primary_class_counts: Dict[str, int] = field(default_factory=dict)
    cycles: List[Dict[str, Any]] = field(default_factory=list)
    recent_predictions_df: Optional[pd.DataFrame] = None
    comparison_summary: Dict[str, Any] = field(default_factory=dict)
    processed_cycle_ids: Set[int] = field(default_factory=set)

    # Mandatory Visible Live-Analysis Fields
    recent_packets: List[Dict[str, Any]] = field(default_factory=list)
    inspected_flows: List[Dict[str, Any]] = field(default_factory=list)
    comparison_flows: List[Dict[str, Any]] = field(default_factory=list)
    comparison_flows_df: Optional[pd.DataFrame] = None
    primary_predictions_records: List[Dict[str, Any]] = field(default_factory=list)


class LiveCaptureManager:
    """Singleton controller orchestrating passive live capture, 15-second inference cycles,
    default cascade detection, and five-model environmental comparison."""

    _instance: Optional["LiveCaptureManager"] = None

    def __init__(self, project_root: Optional[Path] = None):
        if project_root is None:
            self.project_root = Path(__file__).resolve().parent
        else:
            self.project_root = Path(project_root).resolve()

        self.session: LiveCaptureSession = LiveCaptureSession()
        self._python_flow_exe = self._resolve_flow_python()
        self._resource_monitor = WindowsProcessResourceMonitor()
        self._pipeline_cache: Dict[str, EAIDSPipeline] = {}

    @classmethod
    def get_instance(cls, project_root: Optional[Path] = None) -> "LiveCaptureManager":
        if cls._instance is None:
            cls._instance = cls(project_root=project_root)
        return cls._instance

    def _resolve_flow_python(self) -> Path:
        """Resolve python executable in .venv-flow or current venv."""
        venv_flow_win = self.project_root / ".venv-flow" / "Scripts" / "python.exe"
        venv_flow_posix = self.project_root / ".venv-flow" / "bin" / "python"

        if venv_flow_win.exists():
            return venv_flow_win
        if venv_flow_posix.exists():
            return venv_flow_posix

        return Path(sys.executable)

    def get_pipeline(self, mode: str = "cascade", threshold: int = 3) -> EAIDSPipeline:
        """Retrieve or cache the canonical EA-IDS inference pipeline."""
        key = f"{mode}_{threshold}" if mode == "cascade" else mode
        if key not in self._pipeline_cache:
            self._pipeline_cache[key] = EAIDSPipeline(
                project_root=self.project_root,
                mode=mode,
                leaf_support_threshold=threshold,
            )
        return self._pipeline_cache[key]

    def get_available_interfaces(self) -> Dict:
        """Enumerate host interfaces via capture_worker in .venv-flow."""
        worker_script = self.project_root / "capture_worker.py"
        if not worker_script.exists():
            return {
                "status": "error",
                "error_type": "WORKER_MISSING",
                "message": f"Capture worker script missing at: {worker_script}",
                "interfaces": [],
            }

        cmd = [str(self._python_flow_exe), str(worker_script), "--list-interfaces"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            if res.returncode == 0:
                data = json.loads(res.stdout)

                from network_interface_detector import (
                    enrich_interface_metadata,
                    sort_interfaces_by_relevance,
                )
                raw_ifs = data.get("interfaces", [])
                enriched_ifs = [enrich_interface_metadata(i) for i in raw_ifs]
                data["interfaces"] = sort_interfaces_by_relevance(enriched_ifs)
                return data
            else:
                try:
                    err_json = json.loads(res.stdout)
                    return err_json
                except Exception:
                    return {
                        "status": "error",
                        "error_type": "SUBPROCESS_FAILURE",
                        "message": (
                            f"Interface enumeration failed (code {res.returncode}): "
                            f"{res.stderr.strip() or res.stdout.strip()}"
                        ),
                        "interfaces": [],
                    }
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "error_type": "TIMEOUT",
                "message": "Interface enumeration timed out. Ensure network drivers (Npcap) are responding.",
                "interfaces": [],
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_type": "SYSTEM_ERROR",
                "message": f"Failed to run interface enumeration: {exc}",
                "interfaces": [],
            }

    def detect_active_interface(self, interfaces_data: Optional[Dict] = None) -> Dict[str, Any]:
        """Automatically detect the active network interface currently being used
        for network/internet connectivity using reliable OS routing and IP data.
        
        Returns detection result dict from network_interface_detector.
        """
        from network_interface_detector import detect_active_network_interface
        
        if interfaces_data is None:
            interfaces_data = self.get_available_interfaces()
            
        interfaces = interfaces_data.get("interfaces", [])
        default_route = interfaces_data.get("default_route")
        
        return detect_active_network_interface(
            interfaces=interfaces,
            scapy_default_route=default_route,
        )

    def validate_interface_available(self, interface_id: str) -> Tuple[bool, str]:
        """Verify that the chosen interface is currently present and enumerated on the system.
        
        Returns:
            (is_available, error_message_if_not)
        """
        if not interface_id or not str(interface_id).strip():
            return False, "No interface specified. Explicit interface selection is mandatory."
        
        if str(interface_id).startswith("replay:"):
            return True, ""
            
        data = self.get_available_interfaces()
        if data.get("status") == "error":
            return False, f"Could not verify interface availability: {data.get('message', 'Unknown driver error')}"
            
        interfaces = data.get("interfaces", [])
        matched = any(
            iface.get("id") == interface_id
            or iface.get("name") == interface_id
            or iface.get("pcap_name") == interface_id
            for iface in interfaces
        )
            
        if not matched:
            return False, (
                f"Selected interface '{interface_id}' is no longer available or was disconnected. "
                f"Please refresh the interface list or select another active interface."
            )
        return True, ""

    # ─────────────────────────────────────────────────────────────────────────
    # Milestone E1 Single-Shot Capture Methods (Preserved)
    # ─────────────────────────────────────────────────────────────────────────

    def start_capture(
        self,
        interface_id: str,
        interface_name: str = "Unknown",
        duration: float = 10.0,
        packet_limit: int = 100,
    ) -> LiveCaptureSession:
        """Initiate single-shot bounded passive capture (E1 Prototype)."""
        if not interface_id or not interface_id.strip():
            raise ValueError(
                "Explicit interface selection is mandatory. "
                "Automatic selection or silent guessing is prohibited."
            )

        if self.session.state == CaptureState.CAPTURING and self.session.process:
            if self.session.process.poll() is None:
                raise RuntimeError(
                    f"A capture worker (PID {self.session.pid}) is already running on "
                    f"interface '{self.session.interface_name}'. Duplicate capture workers are prohibited."
                )

        duration = max(1.0, min(float(duration), 120.0))
        packet_limit = max(1, min(int(packet_limit), 5000))

        temp_dir = Path(tempfile.mkdtemp(prefix="greencyber_live_"))
        temp_pcap = temp_dir / "live_capture_temp.pcap"
        status_file = temp_dir / "capture_status.json"

        worker_script = self.project_root / "capture_worker.py"
        cmd = [
            str(self._python_flow_exe),
            str(worker_script),
            "--capture",
            "--interface", interface_id,
            "--duration", str(duration),
            "--packet-limit", str(packet_limit),
            "--output-pcap", str(temp_pcap),
            "--status-file", str(status_file),
        ]

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            self.session = LiveCaptureSession(
                state=CaptureState.ERROR,
                selected_interface=interface_id,
                interface_name=interface_name,
                error_message=f"Failed to spawn capture worker: {exc}",
            )
            return self.session

        self.session = LiveCaptureSession(
            state=CaptureState.CAPTURING,
            selected_interface=interface_id,
            interface_name=interface_name,
            duration_limit=duration,
            packet_limit=packet_limit,
            start_time=time.time(),
            temp_dir=temp_dir,
            temp_pcap=temp_pcap,
            status_file=status_file,
            process=process,
            pid=process.pid,
            is_continuous=False,
        )
        return self.session

    def stop_capture(self) -> LiveCaptureSession:
        """Explicitly stop capture session."""
        if self.session.is_continuous:
            return self.stop_continuous_capture()

        if self.session.state != CaptureState.CAPTURING or not self.session.process:
            return self.session

        proc = self.session.process
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        self.session.state = CaptureState.STOPPED
        self.session.elapsed_seconds = round(time.time() - self.session.start_time, 2)
        self._read_status_file()
        return self.session

    def _read_status_file(self):
        if self.session.status_file and self.session.status_file.exists():
            try:
                content = self.session.status_file.read_text(encoding="utf-8")
                if content:
                    data = json.loads(content)
                    self.session.packets_captured = data.get("packets_captured", self.session.packets_captured)
                    self.session.elapsed_seconds = data.get("elapsed_seconds", self.session.elapsed_seconds)
            except Exception:
                pass

        if self.session.temp_dir and self.session.temp_dir.exists():
            pkts_file = self.session.temp_dir / "recent_packets.json"
            if pkts_file.exists():
                try:
                    pkts_content = pkts_file.read_text(encoding="utf-8")
                    if pkts_content:
                        self.session.recent_packets = json.loads(pkts_content)
                except Exception:
                    pass

    def poll_capture(self) -> LiveCaptureSession:
        """Poll status of single-shot capture session."""
        if self.session.is_continuous:
            return self.poll_continuous_capture()

        if self.session.state != CaptureState.CAPTURING:
            return self.session

        proc = self.session.process
        if proc is None:
            self.session.state = CaptureState.INACTIVE
            return self.session

        self._read_status_file()
        self.session.elapsed_seconds = round(time.time() - self.session.start_time, 2)

        ret = proc.poll()
        if ret is not None:
            stdout, stderr = proc.communicate()
            if ret == 0:
                self.session.state = CaptureState.COMPLETED
                self._read_status_file()
            else:
                self.session.state = CaptureState.ERROR
                try:
                    err_json = json.loads(stdout)
                    self.session.error_message = err_json.get("message", f"Worker exited with code {ret}")
                except Exception:
                    self.session.error_message = (
                        stderr.strip() or stdout.strip() or f"Capture worker exited with code {ret}"
                    )

        return self.session

    def extract_session_flows(self) -> Tuple[LiveCaptureSession, Optional[pd.DataFrame]]:
        """Extract canonical 79-feature flows for E1 single-shot session."""
        if self.session.state not in (CaptureState.COMPLETED, CaptureState.STOPPED):
            return self.session, None

        if not self.session.temp_pcap or not self.session.temp_pcap.exists():
            self.session.state = CaptureState.ERROR
            self.session.error_message = "No temporary PCAP file found to extract flows from."
            return self.session, None

        pcap_size = self.session.temp_pcap.stat().st_size
        if pcap_size == 0 or self.session.packets_captured == 0:
            self.session.state = CaptureState.COMPLETED
            self.session.flows_extracted = 0
            self.session.flows_accepted = 0
            self.session.flows_rejected = 0
            self.session.extracted_df = pd.DataFrame()
            try:
                self.session.temp_pcap.unlink()
            except OSError:
                pass
            return self.session, pd.DataFrame()

        self.session.state = CaptureState.EXTRACTING

        extractor_script = self.project_root / "extract_pcap_flows.py"
        temp_csv = self.session.temp_dir / "extracted_live_flows.csv"

        cmd = [
            str(self._python_flow_exe),
            str(extractor_script),
            str(self.session.temp_pcap),
            str(temp_csv),
        ]

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                self.session.state = CaptureState.ERROR
                self.session.error_message = f"Flow extraction failed: {res.stderr.strip() or res.stdout.strip()}"
                return self.session, None

            # PRIVACY SAFEGUARD: Delete raw PCAP immediately upon flow extraction!
            try:
                if self.session.temp_pcap.exists():
                    self.session.temp_pcap.unlink()
            except OSError:
                pass

            if not temp_csv.exists() or temp_csv.stat().st_size == 0:
                self.session.state = CaptureState.COMPLETED
                self.session.flows_extracted = 0
                self.session.flows_accepted = 0
                self.session.flows_rejected = 0
                self.session.extracted_df = pd.DataFrame()
                return self.session, pd.DataFrame()

            raw_df = pd.read_csv(temp_csv)
            self.session.flows_extracted = len(raw_df)

            try:
                temp_csv.unlink()
            except OSError:
                pass

            features_df, metadata_df, errors, warnings = validate_ea_ids_input(raw_df)
            if features_df is None:
                self.session.flows_accepted = 0
                self.session.flows_rejected = len(raw_df)
                self.session.state = CaptureState.ERROR
                self.session.error_message = "; ".join(errors)
                return self.session, None

            self.session.flows_accepted = len(features_df)
            self.session.flows_rejected = len(raw_df) - len(features_df)

            missing_counts = features_df.isnull().sum()
            self.session.missing_feature_counts = {
                col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0
            }

            non_finite = {}
            for col in features_df.columns:
                n_inf = int(np.isinf(features_df[col].to_numpy(dtype=float, na_value=0.0)).sum())
                if n_inf > 0:
                    non_finite[col] = n_inf
            self.session.non_finite_feature_counts = non_finite

            combined_df = pd.concat([metadata_df, features_df], axis=1) if not metadata_df.empty else features_df
            self.session.extracted_df = combined_df
            self.session.state = CaptureState.COMPLETED
            return self.session, combined_df

        except Exception as exc:
            self.session.state = CaptureState.ERROR
            self.session.error_message = f"Flow extraction error: {exc}"
            return self.session, None

    # ─────────────────────────────────────────────────────────────────────────
    # Milestone E2 Continuous Live Detection & Five-Model Comparison Methods
    # ─────────────────────────────────────────────────────────────────────────

    def start_continuous_capture(
        self,
        interface_id: str = "",
        interface_name: str = "Unknown",
        target_interval: float = 15.0,
        primary_detector: str = "cascade",
        cascade_threshold: int = 3,
        comparison_mode: bool = False,
        replay_pcap: Optional[Path] = None,
        replay_speed: float = 1.0,
        max_buffer_flows: int = 2000,
    ) -> LiveCaptureSession:
        """Initiate continuous passive network monitoring with 15-second inference cycles."""
        # SAFEGUARD 1: Explicit interface mandatory unless replay_pcap provided
        if not replay_pcap and (not interface_id or not interface_id.strip()):
            raise ValueError(
                "Explicit interface selection is mandatory. "
                "Automatic selection or silent guessing is prohibited."
            )

        # SAFEGUARD 2: Duplicate worker prevention
        if self.session.state == CaptureState.CAPTURING and self.session.process:
            if self.session.process.poll() is None:
                raise RuntimeError(
                    f"A capture worker (PID {self.session.pid}) is already running on "
                    f"interface '{self.session.interface_name}'. Duplicate capture workers are prohibited."
                )

        target_interval = max(1.0, float(target_interval))
        sess_id = f"session_{int(time.time())}"
        temp_dir = Path(tempfile.mkdtemp(prefix="greencyber_cont_"))
        status_file = temp_dir / "continuous_status.json"

        worker_script = self.project_root / "capture_worker.py"
        cmd = [
            str(self._python_flow_exe),
            str(worker_script),
            "--continuous",
            "--cycle-interval", str(target_interval),
            "--output-dir", str(temp_dir),
            "--max-buffer-flows", str(max_buffer_flows),
        ]

        if replay_pcap:
            cmd.extend([
                "--replay-pcap", str(replay_pcap),
                "--replay-speed", str(replay_speed),
            ])
            interface_name = f"Replay: {Path(replay_pcap).name}"
            interface_id = f"replay:{Path(replay_pcap).name}"
        else:
            cmd.extend(["--interface", interface_id])

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            self.session = LiveCaptureSession(
                state=CaptureState.ERROR,
                selected_interface=interface_id,
                interface_name=interface_name,
                error_message=f"Failed to spawn continuous capture worker: {exc}",
            )
            return self.session

        self.session = LiveCaptureSession(
            state=CaptureState.CAPTURING,
            selected_interface=interface_id,
            interface_name=interface_name,
            start_time=time.time(),
            temp_dir=temp_dir,
            status_file=status_file,
            process=process,
            pid=process.pid,
            is_continuous=True,
            target_cycle_interval=target_interval,
            primary_detector=primary_detector,
            cascade_threshold=cascade_threshold,
            comparison_mode=comparison_mode,
            session_id=sess_id,
            processed_cycle_ids=set(),
            cycles=[],
            primary_class_counts={},
            comparison_summary={},
        )
        return self.session

    def poll_continuous_capture(self) -> LiveCaptureSession:
        """Poll continuous capture session, ingest ready cycle batches, and execute inference."""
        if not self.session.is_continuous:
            return self.session

        if self.session.state not in (CaptureState.CAPTURING, CaptureState.STOPPED):
            return self.session

        self.session.elapsed_seconds = round(time.time() - self.session.start_time, 2)

        # Check worker process health
        if self.session.process:
            ret = self.session.process.poll()
            if ret is not None and self.session.state == CaptureState.CAPTURING:
                stdout, stderr = self.session.process.communicate()
                if ret != 0:
                    self.session.state = CaptureState.ERROR
                    try:
                        err_json = json.loads(stdout)
                        self.session.error_message = err_json.get("message", f"Worker exited with code {ret}")
                    except Exception:
                        self.session.error_message = (
                            stderr.strip() or stdout.strip() or f"Worker exited with code {ret}"
                        )
                else:
                    self.session.state = CaptureState.COMPLETED

        # Read latest continuous_status.json
        if self.session.status_file and self.session.status_file.exists():
            try:
                status_txt = self.session.status_file.read_text(encoding="utf-8")
                if status_txt:
                    s_data = json.loads(status_txt)
                    self.session.packets_captured = s_data.get("packets_captured", self.session.packets_captured)
                    self.session.buffer_size_active = s_data.get("flows_in_buffer", 0)
                    self.session.dropped_flows_total = s_data.get("dropped_flows", 0)
                    if s_data.get("status") in ("completed", "stopped") and self.session.state == CaptureState.CAPTURING:
                        self.session.state = CaptureState[s_data["status"].upper()]
            except Exception:
                pass

        # Read recent packet metadata for visible live packet feed
        if self.session.temp_dir and self.session.temp_dir.exists():
            pkts_file = self.session.temp_dir / "recent_packets.json"
            if pkts_file.exists():
                try:
                    pkts_content = pkts_file.read_text(encoding="utf-8")
                    if pkts_content:
                        self.session.recent_packets = json.loads(pkts_content)
                except Exception:
                    pass

        # Ingest and process any newly written cycles in order
        if self.session.temp_dir and self.session.temp_dir.exists():
            meta_files = sorted(self.session.temp_dir.glob("cycle_*_meta.json"))
            for mf in meta_files:
                try:
                    meta = json.loads(mf.read_text(encoding="utf-8"))
                    c_id = meta.get("cycle_id", 0)
                    if c_id not in self.session.processed_cycle_ids:
                        self._process_continuous_cycle(meta)
                        self.session.processed_cycle_ids.add(c_id)
                except Exception:
                    pass

        return self.session

    def _process_continuous_cycle(self, meta: Dict[str, Any]):
        """Execute primary inference and optional five-model comparison for an emitted cycle."""
        c_id = meta.get("cycle_id", 0)
        flows_file_name = meta.get("flows_file")
        flows_completed = meta.get("flows_completed", 0)
        pkts_in_cycle = meta.get("packets_in_cycle", 0)

        t_proc_start = time.perf_counter()
        cycle_record: Dict[str, Any] = {
            "cycle_id": c_id,
            "timestamp": meta.get("timestamp", time.time()),
            "packets_in_cycle": pkts_in_cycle,
            "flows_completed": flows_completed,
            "flows_processed": 0,
            "flows_rejected": 0,
            "primary_detector": self.session.primary_detector,
            "primary_predictions_count": 0,
            "is_complete": True,
            "error_message": None,
            "primary_metrics": {},
            "comparison_metrics": {},
            "agreement": {},
        }

        features_df = None
        raw_df = None
        metadata_df = None

        if flows_file_name and self.session.temp_dir:
            csv_path = self.session.temp_dir / flows_file_name
            if csv_path.exists() and csv_path.stat().st_size > 0:
                try:
                    raw_df = pd.read_csv(csv_path)
                    f_df, m_df, errors, warnings = validate_ea_ids_input(raw_df)
                    if f_df is not None and not f_df.empty:
                        features_df = f_df
                        metadata_df = m_df
                        cycle_record["flows_processed"] = len(features_df)
                        cycle_record["flows_rejected"] = len(raw_df) - len(features_df)
                        self.session.flows_accepted += len(features_df)
                        self.session.flows_rejected += cycle_record["flows_rejected"]
                    else:
                        cycle_record["flows_rejected"] = len(raw_df)
                        self.session.flows_rejected += len(raw_df)
                except Exception as exc:
                    cycle_record["is_complete"] = False
                    cycle_record["error_message"] = f"Failed to parse cycle flows: {exc}"

                # PRIVACY SAFEGUARD: Delete cycle CSV immediately upon loading!
                try:
                    csv_path.unlink()
                except OSError:
                    pass

        self.session.flows_extracted += flows_completed

        # If eligible flows were accepted, run detection
        if features_df is not None and len(features_df) > 0:
            n_samples = len(features_df)

            # Audit missing and non-finite values in this cycle
            for col in features_df.columns:
                m_cnt = int(features_df[col].isnull().sum())
                if m_cnt > 0:
                    self.session.missing_feature_counts[col] = (
                        self.session.missing_feature_counts.get(col, 0) + m_cnt
                    )
                inf_cnt = int(np.isinf(features_df[col].to_numpy(dtype=float, na_value=0.0)).sum())
                if inf_cnt > 0:
                    self.session.non_finite_feature_counts[col] = (
                        self.session.non_finite_feature_counts.get(col, 0) + inf_cnt
                    )

            # Build flow identifiers & timestamps for inspection and comparison tables
            flow_ids = []
            flow_timestamps = []
            for i in range(n_samples):
                fid = ""
                ts_val = None
                if metadata_df is not None and not metadata_df.empty and i < len(metadata_df):
                    row_m = metadata_df.iloc[i]
                    s_ip = str(row_m.get("src_ip", "")).strip()
                    d_ip = str(row_m.get("dst_ip", "")).strip()
                    s_pt = row_m.get("src_port", "")
                    d_pt = row_m.get("dst_port", "")
                    pr = row_m.get("protocol", "")
                    ts_val = row_m.get("timestamp")
                    if s_ip and d_ip:
                        fid = f"{s_ip}:{s_pt} <-> {d_ip}:{d_pt} ({pr})"
                if not fid:
                    fid = f"Flow_{c_id:04d}_{i+1:03d}"

                if ts_val is not None and not pd.isna(ts_val):
                    try:
                        ts_f = float(ts_val)
                        flow_ts_str = time.strftime("%H:%M:%S", time.localtime(ts_f)) + f".{int((ts_f % 1) * 1000):03d}"
                    except Exception:
                        flow_ts_str = str(ts_val)
                else:
                    c_time = meta.get("timestamp", time.time())
                    flow_ts_str = time.strftime("%H:%M:%S", time.localtime(c_time))

                flow_ids.append(fid)
                flow_timestamps.append(flow_ts_str)

            # Canonical preprocessing & 79-feature extraction validation (Requirement D)
            cascade_pipe = self.get_pipeline(mode="cascade", threshold=self.session.cascade_threshold)
            canonical_features = cascade_pipe.feature_columns
            X_imp = cascade_pipe._prepare(features_df, for_dnn=False)
            X_scaled = cascade_pipe.scaler.transform(X_imp)

            # Construct 79-feature inspection views in exact canonical order
            for i in range(n_samples):
                fid = flow_ids[i]
                fts = flow_timestamps[i]
                table_rows = []
                valid_count = 0
                imputed_count = 0
                for feat_idx, feat_col in enumerate(canonical_features):
                    raw_val = np.nan
                    if raw_df is not None and feat_col in raw_df.columns and i < len(raw_df):
                        raw_val = raw_df[feat_col].iloc[i]
                    elif feat_col in features_df.columns:
                        raw_val = features_df[feat_col].iloc[i]

                    imp_val = float(X_imp[i, feat_idx])
                    scaled_val = float(X_scaled[i, feat_idx])

                    if pd.isna(raw_val):
                        status = "Imputed (Missing)"
                        raw_disp = "NaN"
                        imputed_count += 1
                    elif np.isinf(raw_val):
                        status = "Imputed (Non-Finite)"
                        raw_disp = str(raw_val)
                        imputed_count += 1
                    else:
                        status = "Valid (Raw Extracted)"
                        raw_disp = f"{float(raw_val):.4f}" if isinstance(raw_val, (int, float, np.number)) else str(raw_val)
                        valid_count += 1

                    table_rows.append({
                        "#": feat_idx + 1,
                        "Canonical Feature Name": feat_col,
                        "Raw Extracted Value": raw_disp,
                        "Imputed Input (Trees)": f"{imp_val:.4f}",
                        "Scaled Input (DNNs)": f"{scaled_val:.4f}",
                        "Data Quality Status": status,
                    })

                self.session.inspected_flows.append({
                    "flow_id": fid,
                    "timestamp": fts,
                    "cycle_id": c_id,
                    "feature_count": len(canonical_features),
                    "schema_valid": True,
                    "valid_features": valid_count,
                    "imputed_features": imputed_count,
                    "table": table_rows,
                })

            if len(self.session.inspected_flows) > 50:
                self.session.inspected_flows = self.session.inspected_flows[-50:]

            # 1. Primary Detector Execution (Requirement C)
            try:
                prim_pipe = self.get_pipeline(
                    mode=self.session.primary_detector,
                    threshold=self.session.cascade_threshold,
                )

                k0, u0 = self._resource_monitor.get_cpu_times()
                mem0 = self._resource_monitor.get_memory_info()
                t0 = time.perf_counter()

                prim_preds_df = prim_pipe.predict(features_df)

                t_infer = time.perf_counter() - t0
                k1, u1 = self._resource_monitor.get_cpu_times()
                mem1 = self._resource_monitor.get_memory_info()

                delta_cpu = (k1 - k0) + (u1 - u0)
                cpu_util = (
                    (delta_cpu / (t_infer * self._resource_monitor.num_cores)) * 100.0
                    if t_infer > 0 else 0.0
                )

                proxy_data = compute_proxy_energy_carbon(
                    inference_seconds=t_infer,
                    cpu_utilization_pct=cpu_util,
                    flow_count=n_samples,
                )

                cycle_record["primary_metrics"] = {
                    "model": self.session.primary_detector,
                    "inference_latency_ms": t_infer * 1000.0,
                    "per_flow_latency_ms": (t_infer / n_samples) * 1000.0,
                    "throughput_flows_sec": n_samples / t_infer if t_infer > 0 else 0.0,
                    "cpu_time_seconds": delta_cpu,
                    "cpu_utilization_pct": cpu_util,
                    "working_set_mean_mb": mem1["working_set_bytes"] / (1024**2),
                    "working_set_peak_mb": mem1["peak_working_set_bytes"] / (1024**2),
                    "modeled_energy_uj_per_flow": proxy_data["modeled_energy_uj_per_flow"],
                    "modeled_carbon_ug_per_flow": proxy_data["modeled_carbon_ug_co2e_per_flow"],
                    "energy_measured_status": "UNAVAILABLE",
                }

                # Update primary class counts
                for lbl, cnt in prim_preds_df["predicted_label"].value_counts().items():
                    lbl_str = str(lbl)
                    self.session.primary_class_counts[lbl_str] = (
                        self.session.primary_class_counts.get(lbl_str, 0) + int(cnt)
                    )

                cycle_record["primary_predictions_count"] = n_samples

                # Record primary prediction rows
                for i in range(n_samples):
                    p_lbl = str(prim_preds_df["predicted_label"].iloc[i])
                    p_model = str(prim_preds_df["model_name"].iloc[i])
                    p_lat = float(prim_preds_df["per_flow_latency_ms"].iloc[i])

                    conf_str = "N/A"
                    if "leaf_support" in prim_preds_df.columns:
                        ls = prim_preds_df["leaf_support"].iloc[i]
                        routed = prim_preds_df.get("routed_to_random_forest", [False] * n_samples).iloc[i] if "routed_to_random_forest" in prim_preds_df.columns else False
                        if routed:
                            conf_str = f"Routed to RF (Leaf: {int(ls)})"
                        elif not pd.isna(ls) and int(ls) > 0:
                            conf_str = f"Leaf Support: {int(ls)}"

                    self.session.primary_predictions_records.append({
                        "flow_id": flow_ids[i],
                        "timestamp": flow_timestamps[i],
                        "primary_model": p_model,
                        "predicted_label": p_lbl,
                        "predicted_class": p_lbl,
                        "inference_latency_ms": round(p_lat, 3),
                        "per_flow_latency_ms": round(p_lat, 3),
                        "confidence_support": conf_str,
                        "cycle_id": c_id,
                    })

                if len(self.session.primary_predictions_records) > 250:
                    self.session.primary_predictions_records = self.session.primary_predictions_records[-250:]

                self.session.recent_predictions_df = pd.DataFrame(self.session.primary_predictions_records)

            except Exception as exc:
                cycle_record["is_complete"] = False
                cycle_record["error_message"] = f"Primary detector failed: {exc}"
                self.session.incomplete_cycles_count += 1

            # 2. Five-Model Comparison Mode (if enabled - Requirement B)
            if self.session.comparison_mode:
                self._run_five_model_comparison(
                    features_df=features_df,
                    cycle_record=cycle_record,
                    flow_ids=flow_ids,
                    flow_timestamps=flow_timestamps,
                    X_imp=X_imp,
                    X_scaled=X_scaled,
                )

        # Record cycle latency & lag metrics
        t_proc_end = time.perf_counter()
        proc_dur = t_proc_end - t_proc_start
        cycle_record["actual_processing_duration"] = proc_dur
        cycle_record["processing_lag"] = max(0.0, proc_dur - self.session.target_cycle_interval)
        cycle_record["is_delayed"] = proc_dur > self.session.target_cycle_interval

        if cycle_record["is_delayed"]:
            self.session.delayed_cycles_count += 1

        self.session.current_cycle_id = c_id
        self.session.last_cycle_time = meta.get("timestamp", time.time())
        self.session.last_processing_duration = proc_dur
        self.session.processing_lag = cycle_record["processing_lag"]
        self.session.cycles.append(cycle_record)

    def _run_five_model_comparison(
        self,
        features_df: pd.DataFrame,
        cycle_record: Dict[str, Any],
        flow_ids: Optional[List[str]] = None,
        flow_timestamps: Optional[List[str]] = None,
        X_imp: Optional[np.ndarray] = None,
        X_scaled: Optional[np.ndarray] = None,
    ):
        """Evaluate identical flow rows with all 5 models and compute agreement & resource telemetry."""
        n_samples = len(features_df)
        if flow_ids is None or len(flow_ids) < n_samples:
            c_id = cycle_record.get("cycle_id", 0)
            flow_ids = [f"Flow_{c_id:04d}_{i+1:03d}" for i in range(n_samples)]
        if flow_timestamps is None or len(flow_timestamps) < n_samples:
            now_str = time.strftime("%H:%M:%S", time.localtime(cycle_record.get("timestamp", time.time())))
            flow_timestamps = [now_str] * n_samples

        cascade_pipe = self.get_pipeline(mode="cascade", threshold=self.session.cascade_threshold)

        # Canonical preprocessing: imputed unscaled for trees, scaled for DNNs
        try:
            t_prep0 = time.perf_counter()
            if X_imp is None:
                X_imp = cascade_pipe._prepare(features_df, for_dnn=False)
            t_tree_prep = time.perf_counter() - t_prep0

            t_prep1 = time.perf_counter()
            if X_scaled is None:
                X_scaled = cascade_pipe.scaler.transform(X_imp)
            t_dnn_prep = t_tree_prep + (time.perf_counter() - t_prep1)
        except Exception as exc:
            cycle_record["is_complete"] = False
            cycle_record["error_message"] = f"Preprocessing failed during comparison: {exc}"
            self.session.incomplete_cycles_count += 1
            return

        dt_model = cascade_pipe.tree
        rf_model = cascade_pipe.rf
        encoder = cascade_pipe.encoder

        # Define 5 models
        models_to_test = [
            ("Decision Tree", "tree", False, t_tree_prep),
            ("Random Forest", "rf", False, t_tree_prep),
            ("DT + RF Cascade", "cascade", False, t_tree_prep),
            ("Original DNN", "dnn", True, t_dnn_prep),
            ("Class-Weighted DNN", "dnn_weighted", True, t_dnn_prep),
        ]

        model_predictions: Dict[str, np.ndarray] = {}
        model_latencies: Dict[str, float] = {}
        model_errors: Dict[str, str] = {}
        comp_metrics: Dict[str, Dict[str, Any]] = {}

        for m_name, m_mode, needs_scale, prep_sec in models_to_test:
            try:
                pipe = self.get_pipeline(mode=m_mode, threshold=self.session.cascade_threshold)
                X_in = X_scaled if needs_scale else X_imp

                k0, u0 = self._resource_monitor.get_cpu_times()
                mem0 = self._resource_monitor.get_memory_info()
                t0 = time.perf_counter()

                if m_mode == "tree":
                    raw_preds = dt_model.predict(X_in)
                elif m_mode == "rf":
                    raw_preds = rf_model.predict(X_in)
                elif m_mode == "cascade":
                    tree_preds = dt_model.predict(X_in)
                    leaf_ids = dt_model.apply(X_in)
                    leaf_support = dt_model.tree_.n_node_samples[leaf_ids]
                    routed = leaf_support <= self.session.cascade_threshold
                    raw_preds = tree_preds.copy()
                    if routed.any():
                        raw_preds[routed] = rf_model.predict(X_in[routed])
                elif m_mode in ("dnn", "dnn_weighted"):
                    dnn_net = pipe.dnn
                    probs = dnn_net.predict(X_in, batch_size=min(n_samples, 2048), verbose=0)
                    raw_preds = np.argmax(probs, axis=1)

                t_infer = time.perf_counter() - t0
                k1, u1 = self._resource_monitor.get_cpu_times()
                mem1 = self._resource_monitor.get_memory_info()

                labels = encoder.inverse_transform(raw_preds)
                model_predictions[m_name] = labels
                per_fl_ms = (t_infer / n_samples) * 1000.0 if n_samples > 0 else 0.0
                model_latencies[m_name] = per_fl_ms

                delta_cpu = (k1 - k0) + (u1 - u0)
                cpu_util = (
                    (delta_cpu / (t_infer * self._resource_monitor.num_cores)) * 100.0
                    if t_infer > 0 else 0.0
                )

                proxy_data = compute_proxy_energy_carbon(
                    inference_seconds=t_infer,
                    cpu_utilization_pct=cpu_util,
                    flow_count=n_samples,
                )

                total_time = prep_sec + t_infer

                comp_metrics[m_name] = {
                    "model_name": m_name,
                    "preprocessing": "Imputed + Scaled" if needs_scale else "Imputed (Unscaled)",
                    "inference_latency_ms": t_infer * 1000.0,
                    "per_flow_latency_ms": per_fl_ms,
                    "total_latency_ms": total_time * 1000.0,
                    "total_per_flow_ms": (total_time / n_samples) * 1000.0 if n_samples > 0 else 0.0,
                    "throughput_flows_sec": n_samples / t_infer if t_infer > 0 else 0.0,
                    "e2e_throughput_flows_sec": n_samples / total_time if total_time > 0 else 0.0,
                    "cpu_time_seconds": delta_cpu,
                    "cpu_utilization_pct": cpu_util,
                    "working_set_mean_mb": mem1["working_set_bytes"] / (1024**2),
                    "working_set_peak_mb": mem1["peak_working_set_bytes"] / (1024**2),
                    "modeled_energy_uj_per_flow": proxy_data["modeled_energy_uj_per_flow"],
                    "modeled_carbon_ug_per_flow": proxy_data["modeled_carbon_ug_co2e_per_flow"],
                    "energy_measured_status": "UNAVAILABLE",
                }

            except Exception as exc:
                model_errors[m_name] = str(exc)
                cycle_record["is_complete"] = False
                cycle_record["error_message"] = f"Model '{m_name}' failed in comparison: {exc}"
                self.session.incomplete_cycles_count += 1

        # Agreement Analysis across all 5 models
        if len(model_predictions) == 5:
            pred_matrix = np.column_stack([model_predictions[m[0]] for m in models_to_test])
            all_agree = np.all(pred_matrix == pred_matrix[:, [0]], axis=1)
            full_agreement_count = int(np.sum(all_agree))
            full_agreement_pct = (full_agreement_count / n_samples) * 100.0 if n_samples > 0 else 100.0

            # Pairwise agreement with Cascade baseline
            cascade_labels = model_predictions["DT + RF Cascade"]
            pairwise = {}
            for m_name in model_predictions:
                if m_name != "DT + RF Cascade":
                    match_cnt = int(np.sum(model_predictions[m_name] == cascade_labels))
                    pairwise[f"Cascade_vs_{m_name}"] = round((match_cnt / n_samples) * 100.0, 2)

            cycle_record["agreement"] = {
                "full_5model_agreement_count": full_agreement_count,
                "full_5model_disagreement_count": n_samples - full_agreement_count,
                "full_5model_agreement_pct": round(full_agreement_pct, 2),
                "pairwise_with_cascade": pairwise,
            }
        else:
            cycle_record["agreement"] = {
                "full_5model_agreement_count": 0,
                "full_5model_disagreement_count": n_samples,
                "full_5model_agreement_pct": 0.0,
                "pairwise_with_cascade": {},
            }

        cycle_record["comparison_metrics"] = comp_metrics

        # Build per-flow 5-model comparison table rows (Requirement B)
        c_id = cycle_record.get("cycle_id", 0)
        for i in range(n_samples):
            f_id = flow_ids[i] if i < len(flow_ids) else f"Flow_{c_id:04d}_{i+1:03d}"
            f_ts = flow_timestamps[i] if i < len(flow_timestamps) else ""

            dt_str = f"{model_predictions['Decision Tree'][i]} ({model_latencies.get('Decision Tree', 0.0):.2f} ms)" if "Decision Tree" in model_predictions else f"ERROR: {model_errors.get('Decision Tree', 'Failed')[:25]}"
            rf_str = f"{model_predictions['Random Forest'][i]} ({model_latencies.get('Random Forest', 0.0):.2f} ms)" if "Random Forest" in model_predictions else f"ERROR: {model_errors.get('Random Forest', 'Failed')[:25]}"
            casc_str = f"{model_predictions['DT + RF Cascade'][i]} ({model_latencies.get('DT + RF Cascade', 0.0):.2f} ms)" if "DT + RF Cascade" in model_predictions else f"ERROR: {model_errors.get('DT + RF Cascade', 'Failed')[:25]}"
            dnn_str = f"{model_predictions['Original DNN'][i]} ({model_latencies.get('Original DNN', 0.0):.2f} ms)" if "Original DNN" in model_predictions else f"ERROR: {model_errors.get('Original DNN', 'Failed')[:25]}"
            dnn_w_str = f"{model_predictions['Class-Weighted DNN'][i]} ({model_latencies.get('Class-Weighted DNN', 0.0):.2f} ms)" if "Class-Weighted DNN" in model_predictions else f"ERROR: {model_errors.get('Class-Weighted DNN', 'Failed')[:25]}"

            if model_errors:
                agr_status = f"INCOMPLETE ({len(model_errors)} Model Error(s))"
            else:
                p_set = {
                    model_predictions['Decision Tree'][i],
                    model_predictions['Random Forest'][i],
                    model_predictions['DT + RF Cascade'][i],
                    model_predictions['Original DNN'][i],
                    model_predictions['Class-Weighted DNN'][i],
                }
                agr_status = "Full Agreement (5/5)" if len(p_set) == 1 else f"Disagreement ({len(p_set)} distinct classes)"

            self.session.comparison_flows.append({
                "flow_id": f_id,
                "timestamp": f_ts,
                "decision_tree": dt_str,
                "random_forest": rf_str,
                "dt_rf_cascade": casc_str,
                "original_dnn": dnn_str,
                "class_weighted_dnn": dnn_w_str,
                "five_model_agreement": agr_status,
                "cycle_id": c_id,
            })

        if len(self.session.comparison_flows) > 250:
            self.session.comparison_flows = self.session.comparison_flows[-250:]

        self.session.comparison_flows_df = pd.DataFrame(self.session.comparison_flows)

    def stop_continuous_capture(self) -> LiveCaptureSession:
        """Signal clean stop of continuous live monitoring session."""
        if not self.session.is_continuous or self.session.state != CaptureState.CAPTURING:
            return self.session

        if self.session.temp_dir:
            stop_flag = self.session.temp_dir / "stop_requested.flag"
            try:
                stop_flag.write_text("STOP", encoding="utf-8")
            except OSError:
                pass

        proc = self.session.process
        if proc:
            # Allow worker up to 3.5 seconds to cleanly exit and flush remaining cycles
            t_wait_start = time.time()
            while time.time() - t_wait_start < 3.5 and proc.poll() is None:
                time.sleep(0.1)

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        self.session.state = CaptureState.STOPPED
        self.session.elapsed_seconds = round(time.time() - self.session.start_time, 2)

        # Poll one last time to ingest any remaining flushed cycle
        self.poll_continuous_capture()
        return self.session

    def export_telemetry_csv(self) -> str:
        """Export session cycle telemetry and comparison metrics as CSV (no raw payloads!)."""
        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "cycle_id", "timestamp", "packets_in_cycle", "flows_completed", "flows_processed",
            "flows_rejected", "primary_detector", "is_complete", "processing_duration_sec",
            "processing_lag_sec", "is_delayed", "primary_latency_ms", "primary_throughput_fps",
            "primary_cpu_pct", "primary_energy_proxy_uj", "primary_carbon_proxy_ug",
            "full_5model_agreement_pct", "error_message"
        ])

        for c in self.session.cycles:
            p_m = c.get("primary_metrics", {})
            agr = c.get("agreement", {})
            writer.writerow([
                c.get("cycle_id"),
                c.get("timestamp"),
                c.get("packets_in_cycle"),
                c.get("flows_completed"),
                c.get("flows_processed"),
                c.get("flows_rejected"),
                c.get("primary_detector"),
                c.get("is_complete"),
                round(c.get("actual_processing_duration", 0.0), 3),
                round(c.get("processing_lag", 0.0), 3),
                c.get("is_delayed"),
                round(p_m.get("inference_latency_ms", 0.0), 3),
                round(p_m.get("throughput_flows_sec", 0.0), 1),
                round(p_m.get("cpu_utilization_pct", 0.0), 2),
                round(p_m.get("modeled_energy_uj_per_flow", 0.0), 2),
                round(p_m.get("modeled_carbon_ug_per_flow", 0.0), 4),
                agr.get("full_5model_agreement_pct", ""),
                c.get("error_message", ""),
            ])

        return output.getvalue()

    def cleanup(self):
        """Clean up active process, ephemeral directories, and reset session state."""
        if self.session.process and self.session.process.poll() is None:
            try:
                self.session.process.terminate()
                self.session.process.wait(timeout=2)
            except Exception:
                try:
                    self.session.process.kill()
                except Exception:
                    pass

        if self.session.temp_dir and self.session.temp_dir.exists():
            shutil.rmtree(self.session.temp_dir, ignore_errors=True)

        self.session = LiveCaptureSession(state=CaptureState.INACTIVE)
