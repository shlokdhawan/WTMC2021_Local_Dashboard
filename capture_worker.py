"""
capture_worker.py
=================
Low-level passive packet capture worker designed to execute inside `.venv-flow`
where Scapy and CICFlowMeter are installed.

Milestone E2 Continuous Live Detection Architecture:
1. PASSIVE ONLY:
   - Uses Scapy sniff / socket listening in passive listen mode.
   - NEVER calls send(), sendp(), sr(), sr1() or any packet transmission API.
   - NEVER performs ARP scans, port scans, host probing, or active network queries.
2. CONTINUOUS BUFFERING & IN-FLIGHT FLOW CORRECTNESS:
   - Maintains a bounded in-memory `ContinuousFlowBuffer`.
   - In-flight active flows are NOT arbitrarily sliced or truncated across 15-second cycles.
   - Flows are completed and harvested when:
     a) TCP FIN or RST flag is received, OR
     b) Flow inactivity reaches `inactivity_timeout` (default: 15.0s), OR
     c) Flow duration reaches `duration_ceiling` (default: 120.0s).
   - Once completed flows are emitted in a cycle, they are removed from the active buffer
     so they are never re-processed or duplicated across cycles.
   - Bounded buffer protection: If active flows reach `max_buffer_flows` (default: 2000),
     oldest inactive flows are evicted to prevent unbounded memory growth, tracking `dropped_flows`.
3. PRIVACY & RESOURCE PRESERVATION:
   - Packet payload inspection is disabled; raw payloads are NOT logged or persisted.
   - Raw PCAPs are not stored permanently.
   - Flow feature extraction strictly applies canonical 79-feature schema via `flow_to_feature_dict`.
4. DETERMINISTIC REPLAY CAPABILITY:
   - Supports `--replay-pcap` for zero-network automated testing and continuous cycle simulation.
5. CLEAN SHUTDOWN:
   - Handles SIGINT, SIGTERM, and file-based stop triggers (`stop_requested.flag`) gracefully.
"""

import argparse
from collections import deque
import csv
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Flag to signal early stop from signal handlers
_STOP_REQUESTED = False


def _signal_handler(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def list_interfaces() -> dict:
    """Enumerate network interfaces available on the host platform."""
    try:
        import scapy.all as scapy
    except ImportError as e:
        return {
            "status": "error",
            "error_type": "SCAPY_UNAVAILABLE",
            "message": f"Scapy is not available in the capture environment: {e}",
            "interfaces": [],
        }

    interfaces = []
    platform_name = sys.platform

    if platform_name.startswith("win"):
        try:
            import scapy.arch.windows as sw
            win_ifs = sw.get_windows_if_list()
            for iface in win_ifs:
                guid = iface.get("guid", "")
                name = iface.get("name", "")
                desc = iface.get("description", "")
                ips = iface.get("ips", [])
                mac = iface.get("mac", "")
                dev_id = f"\\Device\\NPF_{guid}" if guid else name
                is_loopback = "loopback" in name.lower() or "loopback" in desc.lower()

                interfaces.append({
                    "id": dev_id,
                    "name": name,
                    "description": desc,
                    "guid": guid,
                    "ips": ips if isinstance(ips, list) else [ips] if ips else [],
                    "mac": mac,
                    "is_loopback": is_loopback,
                })
        except Exception as e:
            return {
                "status": "error",
                "error_type": "WINDOWS_ENUMERATION_ERROR",
                "message": (
                    f"Failed to enumerate Windows network interfaces: {e}. "
                    "Ensure Npcap is installed with 'WinPcap API-compatible mode' enabled."
                ),
                "interfaces": [],
            }
    else:
        try:
            if_list = scapy.get_if_list()
            for ifname in if_list:
                interfaces.append({
                    "id": ifname,
                    "name": ifname,
                    "description": f"Network Interface {ifname}",
                    "guid": ifname,
                    "ips": [],
                    "mac": "",
                    "is_loopback": ifname.lower() in ("lo", "lo0"),
                })
        except Exception as e:
            return {
                "status": "error",
                "error_type": "IFACE_ENUMERATION_ERROR",
                "message": f"Failed to enumerate network interfaces: {e}",
                "interfaces": [],
            }

    default_route = None
    try:
        if hasattr(scapy, "conf") and hasattr(scapy.conf, "route"):
            rt = scapy.conf.route.route("8.8.8.8")
            if rt and len(rt) >= 3:
                default_route = {
                    "interface_id": str(rt[0]),
                    "local_ip": str(rt[1]),
                    "gateway_ip": str(rt[2]),
                }
    except Exception:
        pass

    return {
        "status": "success",
        "error_type": None,
        "message": f"Discovered {len(interfaces)} interface(s).",
        "interfaces": interfaces,
        "default_route": default_route,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Flow Buffering & Lifecycle Management
# ─────────────────────────────────────────────────────────────────────────────


class ContinuousFlowBuffer:
    """Bounded in-memory flow buffer managing flow lifecycles, FIN/RST completion,
    inactivity timeouts, duration ceilings, and backpressure eviction."""

    def __init__(
        self,
        max_buffer_flows: int = 2000,
        inactivity_timeout: float = 15.0,
        duration_ceiling: float = 120.0,
    ):
        self.max_buffer_flows = max(1, int(max_buffer_flows))
        self.inactivity_timeout = max(0.1, float(inactivity_timeout))
        self.duration_ceiling = max(0.1, float(duration_ceiling))

        self.active_flows: Dict[str, object] = {}
        self.flow_start_times: Dict[str, float] = {}
        self.flow_latest_times: Dict[str, float] = {}
        self.flow_is_finished: Dict[str, bool] = {}

        self.total_packets_received: int = 0
        self.total_flows_completed: int = 0
        self.total_flows_dropped: int = 0
        self.recent_packets: deque = deque(maxlen=250)

    def add_packet(self, packet, arrival_time: Optional[float] = None) -> bool:
        """Add an incoming packet to the appropriate bidirectional flow."""
        from scapy.layers.inet import IP, TCP, UDP
        from cicflowmeter.features.context import PacketDirection
        from cicflowmeter.flow import Flow, get_packet_flow_key

        if IP not in packet or (TCP not in packet and UDP not in packet):
            return False

        # Ensure synthetic/unbuilt test packets have default header lengths
        if packet[IP].ihl is None:
            packet[IP].ihl = 5
        if TCP in packet and packet[TCP].dataofs is None:
            packet[TCP].dataofs = 5

        pkt_time = (
            float(packet.time)
            if hasattr(packet, "time") and packet.time
            else (arrival_time or time.time())
        )

        direction = PacketDirection.FORWARD
        key = get_packet_flow_key(packet, direction)
        flow = self.active_flows.get(key)

        if flow is None:
            reverse_key = get_packet_flow_key(packet, PacketDirection.REVERSE)
            if reverse_key in self.active_flows:
                key = reverse_key
                flow = self.active_flows[key]
                direction = PacketDirection.REVERSE
            else:
                # Bounded buffer backpressure: evict oldest inactive flow if at capacity
                if len(self.active_flows) >= self.max_buffer_flows:
                    oldest_key = min(
                        self.active_flows.keys(),
                        key=lambda k: self.flow_latest_times.get(k, 0.0),
                    )
                    self.active_flows.pop(oldest_key, None)
                    self.flow_start_times.pop(oldest_key, None)
                    self.flow_latest_times.pop(oldest_key, None)
                    self.flow_is_finished.pop(oldest_key, None)
                    self.total_flows_dropped += 1

                flow = Flow(packet, direction)
                self.active_flows[key] = flow
                self.flow_start_times[key] = pkt_time
                self.flow_latest_times[key] = pkt_time
                self.flow_is_finished[key] = False

        flow.add_packet(packet, direction)
        self.flow_latest_times[key] = pkt_time
        self.total_packets_received += 1

        # Check for explicit TCP FIN or RST flag indicating flow closure
        if TCP in packet:
            tcp = packet[TCP]
            if hasattr(tcp, "flags") and (tcp.flags.F or tcp.flags.R):
                self.flow_is_finished[key] = True

        # Extract packet metadata for live packet feed (NO raw payloads)
        try:
            src_ip = str(packet[IP].src) if IP in packet else ""
            dst_ip = str(packet[IP].dst) if IP in packet else ""
            sport = int(packet[TCP].sport) if TCP in packet else (int(packet[UDP].sport) if UDP in packet else "-")
            dport = int(packet[TCP].dport) if TCP in packet else (int(packet[UDP].dport) if UDP in packet else "-")
            proto_name = "TCP" if TCP in packet else ("UDP" if UDP in packet else str(packet[IP].proto))
            pkt_len = int(len(packet))

            tcp_flags = "-"
            if TCP in packet and hasattr(packet[TCP], "flags"):
                flag_list = []
                f = packet[TCP].flags
                if f.F: flag_list.append("FIN")
                if f.S: flag_list.append("SYN")
                if f.R: flag_list.append("RST")
                if f.P: flag_list.append("PSH")
                if f.A: flag_list.append("ACK")
                if f.U: flag_list.append("URG")
                tcp_flags = ", ".join(flag_list) if flag_list else str(packet[TCP].flags)

            flow_id_str = f"{src_ip}:{sport} <-> {dst_ip}:{dport} ({proto_name})"
            ts_formatted = time.strftime("%H:%M:%S", time.localtime(pkt_time)) + f".{int((pkt_time % 1) * 1000):03d}"

            self.recent_packets.append({
                "timestamp": ts_formatted,
                "epoch": pkt_time,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": sport,
                "dst_port": dport,
                "protocol": proto_name,
                "length_bytes": pkt_len,
                "tcp_flags": tcp_flags,
                "flow_id": flow_id_str,
            })
        except Exception:
            pass

        return True

    def write_recent_packets_file(self, output_dir: Path):
        """Write recent packet metadata for visible live dashboard consumption."""
        try:
            target = output_dir / "recent_packets.json"
            tmp = output_dir / "recent_packets.json.tmp"
            tmp.write_text(json.dumps(list(self.recent_packets)), encoding="utf-8")
            tmp.replace(target)
        except Exception:
            pass

    def harvest_eligible_flows(self, current_time: float) -> List[dict]:
        """Harvest completed, inactive, or duration-ceiling flows into 79-feature dicts.
        Harvested flows are removed from active_flows to prevent re-processing."""
        from extract_pcap_flows import flow_to_feature_dict

        eligible_keys = []
        for key, flow in list(self.active_flows.items()):
            is_fin = self.flow_is_finished.get(key, False)
            latest = self.flow_latest_times.get(key, current_time)
            start = self.flow_start_times.get(key, current_time)

            if is_fin:
                eligible_keys.append(key)
            elif (current_time - latest) >= self.inactivity_timeout:
                eligible_keys.append(key)
            elif (latest - start) >= self.duration_ceiling:
                eligible_keys.append(key)

        harvested_records = []
        for key in eligible_keys:
            flow = self.active_flows.pop(key, None)
            self.flow_start_times.pop(key, None)
            self.flow_latest_times.pop(key, None)
            self.flow_is_finished.pop(key, None)

            if flow is not None:
                try:
                    feat_dict = flow_to_feature_dict(flow)
                    harvested_records.append(feat_dict)
                except Exception:
                    pass

        self.total_flows_completed += len(harvested_records)
        return harvested_records

    def flush_all_flows(self) -> List[dict]:
        """Force flush all remaining flows in buffer upon stop / shutdown."""
        from extract_pcap_flows import flow_to_feature_dict

        harvested_records = []
        keys = list(self.active_flows.keys())
        for key in keys:
            flow = self.active_flows.pop(key, None)
            self.flow_start_times.pop(key, None)
            self.flow_latest_times.pop(key, None)
            self.flow_is_finished.pop(key, None)

            if flow is not None:
                try:
                    feat_dict = flow_to_feature_dict(flow)
                    harvested_records.append(feat_dict)
                except Exception:
                    pass

        self.total_flows_completed += len(harvested_records)
        return harvested_records


# ─────────────────────────────────────────────────────────────────────────────
# Milestone E1 Single-Shot Capture (Preserved Fallback)
# ─────────────────────────────────────────────────────────────────────────────


def run_passive_capture(
    interface: str,
    duration: float,
    packet_limit: int,
    output_pcap: Path,
    status_file: Optional[Path] = None,
) -> dict:
    """Passively capture packets with conservative duration and count bounds (E1 Prototype)."""
    global _STOP_REQUESTED

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    try:
        from scapy.all import sniff, wrpcap
    except ImportError as e:
        return {
            "status": "error",
            "error_type": "SCAPY_UNAVAILABLE",
            "message": f"Scapy capture dependency missing: {e}",
            "packets_captured": 0,
        }

    output_pcap = Path(output_pcap)
    output_pcap.parent.mkdir(parents=True, exist_ok=True)

    captured_packets = []
    recent_packets_single = deque(maxlen=250)
    start_time = time.time()
    last_status_write = 0.0

    def _update_status(status_str: str, current_count: int):
        nonlocal last_status_write
        if not status_file:
            return
        now = time.time()
        if now - last_status_write >= 0.2 or status_str in ("completed", "error", "stopped"):
            last_status_write = now
            try:
                data = {
                    "status": status_str,
                    "packets_captured": current_count,
                    "elapsed_seconds": round(now - start_time, 2),
                    "duration_limit": duration,
                    "packet_limit": packet_limit,
                    "interface": interface,
                    "pid": os.getpid(),
                }
                status_file.write_text(json.dumps(data), encoding="utf-8")
                # Write recent packets file for live feed
                pkts_target = status_file.parent / "recent_packets.json"
                tmp_pkts = status_file.parent / "recent_packets.json.tmp"
                tmp_pkts.write_text(json.dumps(list(recent_packets_single)), encoding="utf-8")
                tmp_pkts.replace(pkts_target)
            except Exception:
                pass

    def _packet_callback(packet):
        captured_packets.append(packet)
        try:
            from scapy.layers.inet import IP, TCP, UDP
            pkt_time = float(packet.time) if hasattr(packet, "time") and packet.time else time.time()
            src_ip = str(packet[IP].src) if IP in packet else ""
            dst_ip = str(packet[IP].dst) if IP in packet else ""
            sport = int(packet[TCP].sport) if TCP in packet else (int(packet[UDP].sport) if UDP in packet else "-")
            dport = int(packet[TCP].dport) if TCP in packet else (int(packet[UDP].dport) if UDP in packet else "-")
            proto_name = "TCP" if TCP in packet else ("UDP" if UDP in packet else str(packet[IP].proto if IP in packet else "OTHER"))
            pkt_len = int(len(packet))
            tcp_flags = "-"
            if TCP in packet and hasattr(packet[TCP], "flags"):
                fl = []
                f = packet[TCP].flags
                if f.F: fl.append("FIN")
                if f.S: fl.append("SYN")
                if f.R: fl.append("RST")
                if f.P: fl.append("PSH")
                if f.A: fl.append("ACK")
                if f.U: fl.append("URG")
                tcp_flags = ", ".join(fl) if fl else str(packet[TCP].flags)
            flow_id_str = f"{src_ip}:{sport} <-> {dst_ip}:{dport} ({proto_name})"
            ts_str = time.strftime("%H:%M:%S", time.localtime(pkt_time)) + f".{int((pkt_time % 1) * 1000):03d}"
            recent_packets_single.append({
                "timestamp": ts_str,
                "epoch": pkt_time,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": sport,
                "dst_port": dport,
                "protocol": proto_name,
                "length_bytes": pkt_len,
                "tcp_flags": tcp_flags,
                "flow_id": flow_id_str,
            })
        except Exception:
            pass
        _update_status("capturing", len(captured_packets))

    def _stop_filter(packet):
        if _STOP_REQUESTED:
            return True
        if len(captured_packets) >= packet_limit:
            return True
        if (time.time() - start_time) >= duration:
            return True
        return False

    _update_status("capturing", 0)

    try:
        sniff(
            iface=interface,
            prn=_packet_callback,
            stop_filter=_stop_filter,
            timeout=duration,
            store=False,
        )
    except PermissionError as e:
        _update_status("error", len(captured_packets))
        return {
            "status": "error",
            "error_type": "PERMISSION_DENIED",
            "message": (
                f"Permission denied accessing capture interface '{interface}': {e}. "
                "Packet capture typically requires administrative privileges or Npcap driver access."
            ),
            "packets_captured": len(captured_packets),
        }
    except Exception as e:
        err_msg = str(e)
        _update_status("error", len(captured_packets))
        return {
            "status": "error",
            "error_type": "SNIFF_EXCEPTION",
            "message": (
                f"Capture failed on interface '{interface}': {err_msg}. "
                "Verify interface availability and driver authorization."
            ),
            "packets_captured": len(captured_packets),
        }

    if captured_packets:
        wrpcap(str(output_pcap), captured_packets)

    final_status = "stopped" if _STOP_REQUESTED else "completed"
    _update_status(final_status, len(captured_packets))

    return {
        "status": final_status,
        "error_type": None,
        "message": f"Captured {len(captured_packets)} packet(s) in {round(time.time() - start_time, 2)}s.",
        "packets_captured": len(captured_packets),
        "output_pcap": str(output_pcap),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Milestone E2 Continuous Capture Worker
# ─────────────────────────────────────────────────────────────────────────────


def _write_cycle_output(
    output_dir: Path,
    cycle_id: int,
    records: List[dict],
    packets_in_cycle: int,
    buffer: ContinuousFlowBuffer,
    start_time: float,
    interface: str,
    status_str: str = "capturing",
):
    """Write cycle flow CSV, cycle metadata JSON, and update continuous status JSON."""
    flows_file = None
    if records:
        flows_file = f"cycle_{cycle_id:05d}_flows.csv"
        csv_path = output_dir / flows_file
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    meta_file = f"cycle_{cycle_id:05d}_meta.json"
    meta_path = output_dir / meta_file
    meta_data = {
        "cycle_id": cycle_id,
        "timestamp": time.time(),
        "packets_total": buffer.total_packets_received,
        "packets_in_cycle": packets_in_cycle,
        "flows_completed": len(records),
        "flows_in_buffer": len(buffer.active_flows),
        "dropped_flows": buffer.total_flows_dropped,
        "flows_file": flows_file,
    }
    meta_path.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")

    # Update atomic continuous status JSON
    status_path = output_dir / "continuous_status.json"
    status_data = {
        "status": status_str,
        "cycle_id": cycle_id,
        "latest_cycle_file": meta_file,
        "packets_captured": buffer.total_packets_received,
        "flows_completed_total": buffer.total_flows_completed,
        "flows_in_buffer": len(buffer.active_flows),
        "dropped_flows": buffer.total_flows_dropped,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "interface": interface,
        "pid": os.getpid(),
        "error_message": None,
    }
    status_path.write_text(json.dumps(status_data, indent=2), encoding="utf-8")
    buffer.write_recent_packets_file(output_dir)


def run_continuous_capture(
    interface: str,
    cycle_interval: float,
    output_dir: Path,
    max_buffer_flows: int = 2000,
    inactivity_timeout: float = 15.0,
    duration_ceiling: float = 120.0,
    replay_pcap: Optional[Path] = None,
    replay_speed: float = 1.0,
) -> dict:
    """Continuous passive packet capture engine with 15-second inference cycles."""
    global _STOP_REQUESTED

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stop_flag_path = output_dir / "stop_requested.flag"

    buffer = ContinuousFlowBuffer(
        max_buffer_flows=max_buffer_flows,
        inactivity_timeout=inactivity_timeout,
        duration_ceiling=duration_ceiling,
    )

    start_time = time.time()
    cycle_id = 1
    last_cycle_time = start_time
    last_cycle_packets = 0

    def check_stop():
        return _STOP_REQUESTED or stop_flag_path.exists()

    # ─────────────────────────────────────────────────────────────────────────
    # PATH A: Deterministic Replay Mode for Automated Verification & Testing
    # ─────────────────────────────────────────────────────────────────────────
    if replay_pcap is not None:
        replay_path = Path(replay_pcap)
        if not replay_path.exists():
            err_data = {
                "status": "error",
                "error_type": "REPLAY_FILE_NOT_FOUND",
                "message": f"Replay PCAP file not found: {replay_path}",
                "pid": os.getpid(),
            }
            (output_dir / "continuous_status.json").write_text(json.dumps(err_data), encoding="utf-8")
            return err_data

        try:
            from scapy.utils import RawPcapReader, PcapNgReader
            from scapy.layers.l2 import Ether
            from scapy.layers.inet import IP

            is_pcapng = replay_path.suffix.lower() == ".pcapng"
            reader = PcapNgReader(str(replay_path)) if is_pcapng else RawPcapReader(str(replay_path))
        except Exception as exc:
            err_data = {
                "status": "error",
                "error_type": "PCAP_READER_ERROR",
                "message": f"Failed to initialize PCAP reader: {exc}",
                "pid": os.getpid(),
            }
            (output_dir / "continuous_status.json").write_text(json.dumps(err_data), encoding="utf-8")
            return err_data

        try:
            pcap_start_time = None
            sim_cycle_start = 0.0

            for entry in reader:
                if check_stop():
                    break

                if is_pcapng:
                    pkt = entry
                    pkt_time = float(pkt.time) if hasattr(pkt, "time") else time.time()
                else:
                    raw_data, meta = entry
                    try:
                        pkt = Ether(raw_data)
                        pkt_time = meta.sec + (meta.usec / 1_000_000.0)
                        pkt.time = pkt_time
                    except Exception:
                        continue

                if pcap_start_time is None:
                    pcap_start_time = pkt_time
                    sim_cycle_start = pkt_time

                # Check if simulated time advances to next cycle
                if (pkt_time - sim_cycle_start) >= cycle_interval:
                    harvested = buffer.harvest_eligible_flows(sim_cycle_start + cycle_interval)
                    pkts_in_cycle = buffer.total_packets_received - last_cycle_packets
                    last_cycle_packets = buffer.total_packets_received

                    _write_cycle_output(
                        output_dir=output_dir,
                        cycle_id=cycle_id,
                        records=harvested,
                        packets_in_cycle=pkts_in_cycle,
                        buffer=buffer,
                        start_time=start_time,
                        interface=f"replay:{replay_path.name}",
                        status_str="capturing",
                    )
                    cycle_id += 1
                    sim_cycle_start += cycle_interval

                    # In replay mode, yield briefly so external controller can poll
                    if replay_speed > 0:
                        time.sleep(0.05 / replay_speed)

                buffer.add_packet(pkt, arrival_time=pkt_time)
                if buffer.total_packets_received % 10 == 0:
                    buffer.write_recent_packets_file(output_dir)

            # Flush remaining packets at end of replay
            final_time = (pkt_time + inactivity_timeout + 1.0) if pcap_start_time else time.time()
            harvested = buffer.harvest_eligible_flows(final_time)
            if not harvested and buffer.active_flows:
                harvested = buffer.flush_all_flows()

            pkts_in_cycle = buffer.total_packets_received - last_cycle_packets
            final_status = "stopped" if check_stop() else "completed"

            _write_cycle_output(
                output_dir=output_dir,
                cycle_id=cycle_id,
                records=harvested,
                packets_in_cycle=pkts_in_cycle,
                buffer=buffer,
                start_time=start_time,
                interface=f"replay:{replay_path.name}",
                status_str=final_status,
            )
            buffer.write_recent_packets_file(output_dir)

        finally:
            reader.close()

        return {
            "status": final_status,
            "packets_captured": buffer.total_packets_received,
            "flows_completed_total": buffer.total_flows_completed,
            "dropped_flows": buffer.total_flows_dropped,
            "cycles_written": cycle_id,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # PATH B: Authorized Live Network Passive Capture Mode
    # ─────────────────────────────────────────────────────────────────────────
    try:
        from scapy.all import sniff
    except ImportError as e:
        err_data = {
            "status": "error",
            "error_type": "SCAPY_UNAVAILABLE",
            "message": f"Scapy capture dependency missing: {e}",
            "pid": os.getpid(),
        }
        (output_dir / "continuous_status.json").write_text(json.dumps(err_data), encoding="utf-8")
        return err_data

    def _packet_cb(packet):
        buffer.add_packet(packet)

    def _stop_filter(packet):
        return check_stop()

    try:
        while not check_stop():
            cycle_loop_start = time.time()
            # Sniff in small slices (up to 1s) to remain responsive to stop signals
            while (time.time() - cycle_loop_start) < cycle_interval and not check_stop():
                remaining = cycle_interval - (time.time() - cycle_loop_start)
                sniff_timeout = min(1.0, max(0.1, remaining))
                sniff(
                    iface=interface,
                    prn=_packet_cb,
                    stop_filter=_stop_filter,
                    timeout=sniff_timeout,
                    store=False,
                )
                buffer.write_recent_packets_file(output_dir)

            # Cycle completed or stop requested
            now = time.time()
            harvested = buffer.harvest_eligible_flows(now)
            pkts_in_cycle = buffer.total_packets_received - last_cycle_packets
            last_cycle_packets = buffer.total_packets_received

            cur_status = "stopped" if check_stop() else "capturing"
            _write_cycle_output(
                output_dir=output_dir,
                cycle_id=cycle_id,
                records=harvested,
                packets_in_cycle=pkts_in_cycle,
                buffer=buffer,
                start_time=start_time,
                interface=interface,
                status_str=cur_status,
            )

            if check_stop():
                break

            cycle_id += 1

    except PermissionError as e:
        err_data = {
            "status": "error",
            "error_type": "PERMISSION_DENIED",
            "message": (
                f"Permission denied accessing capture interface '{interface}': {e}. "
                "Packet capture requires administrative privileges or Npcap driver access."
            ),
            "pid": os.getpid(),
        }
        (output_dir / "continuous_status.json").write_text(json.dumps(err_data), encoding="utf-8")
        return err_data
    except Exception as e:
        err_data = {
            "status": "error",
            "error_type": "SNIFF_EXCEPTION",
            "message": f"Capture error on interface '{interface}': {e}",
            "pid": os.getpid(),
        }
        (output_dir / "continuous_status.json").write_text(json.dumps(err_data), encoding="utf-8")
        return err_data

    # Final cleanup on exit
    final_status = "stopped" if check_stop() else "completed"
    if buffer.active_flows and final_status == "stopped":
        remaining_harvest = buffer.flush_all_flows()
        if remaining_harvest:
            cycle_id += 1
            _write_cycle_output(
                output_dir=output_dir,
                cycle_id=cycle_id,
                records=remaining_harvest,
                packets_in_cycle=0,
                buffer=buffer,
                start_time=start_time,
                interface=interface,
                status_str=final_status,
            )

    return {
        "status": final_status,
        "packets_captured": buffer.total_packets_received,
        "flows_completed_total": buffer.total_flows_completed,
        "dropped_flows": buffer.total_flows_dropped,
        "cycles_written": cycle_id,
    }


def main():
    parser = argparse.ArgumentParser(description="GreenCyber Passive Packet Capture Worker")
    parser.add_argument("--list-interfaces", action="store_true", help="Enumerate available capture interfaces")
    parser.add_argument("--capture", action="store_true", help="Start bounded passive capture session (E1 single-shot)")
    parser.add_argument("--continuous", action="store_true", help="Start continuous multi-cycle passive capture (Milestone E2)")
    parser.add_argument("--interface", type=str, default="", help="Capture network interface ID or name")
    parser.add_argument("--duration", type=float, default=10.0, help="Capture timeout in seconds for E1 mode (default: 10s)")
    parser.add_argument("--packet-limit", type=int, default=100, help="Max packets to capture for E1 mode (default: 100)")
    parser.add_argument("--output-pcap", type=str, default="", help="Destination path for temporary PCAP in E1 mode")
    parser.add_argument("--status-file", type=str, default="", help="Path for JSON progress status updates")

    # Milestone E2 continuous parameters
    parser.add_argument("--cycle-interval", type=float, default=15.0, help="Target inference cycle interval (default: 15.0s)")
    parser.add_argument("--output-dir", type=str, default="", help="Directory for continuous session cycles and status")
    parser.add_argument("--max-buffer-flows", type=int, default=2000, help="Max active in-flight flows in memory (default: 2000)")
    parser.add_argument("--inactivity-timeout", type=float, default=15.0, help="Flow inactivity completion timeout (default: 15.0s)")
    parser.add_argument("--duration-ceiling", type=float, default=120.0, help="Flow duration completion ceiling (default: 120.0s)")
    parser.add_argument("--replay-pcap", type=str, default="", help="Optional deterministic replay PCAP file for testing")
    parser.add_argument("--replay-speed", type=float, default=1.0, help="Replay acceleration factor for testing")

    args = parser.parse_args()

    if args.list_interfaces:
        result = list_interfaces()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result["status"] == "success" else 1)

    if args.capture:
        if not args.interface:
            res = {
                "status": "error",
                "error_type": "MISSING_INTERFACE",
                "message": "Explicit interface selection is mandatory. Automatic interface selection is prohibited.",
                "packets_captured": 0,
            }
            print(json.dumps(res, indent=2))
            sys.exit(1)

        if not args.output_pcap:
            res = {
                "status": "error",
                "error_type": "MISSING_OUTPUT_PATH",
                "message": "Output PCAP path is mandatory.",
                "packets_captured": 0,
            }
            print(json.dumps(res, indent=2))
            sys.exit(1)

        status_path = Path(args.status_file) if args.status_file else None
        res = run_passive_capture(
            interface=args.interface,
            duration=args.duration,
            packet_limit=args.packet_limit,
            output_pcap=Path(args.output_pcap),
            status_file=status_path,
        )
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["status"] in ("completed", "stopped") else 1)

    if args.continuous:
        if not args.interface and not args.replay_pcap:
            res = {
                "status": "error",
                "error_type": "MISSING_INTERFACE",
                "message": "Explicit interface selection is mandatory for live capture. Automatic selection is prohibited.",
                "packets_captured": 0,
            }
            print(json.dumps(res, indent=2))
            sys.exit(1)

        if not args.output_dir:
            res = {
                "status": "error",
                "error_type": "MISSING_OUTPUT_DIR",
                "message": "Output directory is mandatory for continuous monitoring mode.",
                "packets_captured": 0,
            }
            print(json.dumps(res, indent=2))
            sys.exit(1)

        replay_path = Path(args.replay_pcap) if args.replay_pcap else None
        res = run_continuous_capture(
            interface=args.interface,
            cycle_interval=args.cycle_interval,
            output_dir=Path(args.output_dir),
            max_buffer_flows=args.max_buffer_flows,
            inactivity_timeout=args.inactivity_timeout,
            duration_ceiling=args.duration_ceiling,
            replay_pcap=replay_path,
            replay_speed=args.replay_speed,
        )
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["status"] in ("completed", "stopped") else 1)

    parser.print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()
