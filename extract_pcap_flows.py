"""
Flow Extractor for PCAP and PCAPNG files
========================================
Extracts bidirectional network flows and calculates CICFlowMeter features,
including the corrected CWR flag count.

Usage:
    python extract_pcap_flows.py <input.pcap|input.pcapng> <output_flows.csv>
"""

import csv
import sys
from pathlib import Path

from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import Ether
from scapy.utils import PcapNgReader, RawPcapReader

from cicflowmeter.features.context import PacketDirection
from cicflowmeter.features.flag_count import FlagCount
from cicflowmeter.flow import Flow, get_packet_flow_key


def get_transport_header_size(packet) -> int:
    """Return transport layer header size matching Java CICFlowMeter semantics:
    - TCP: tcpHeaderBytes (dataofs * 4, typically 20-60 bytes).
    - UDP: udpHeaderBytes (8 bytes).
    Handles both wire-dissected and synthetic Scapy packets safely.
    """
    if TCP in packet:
        tcp = packet[TCP]
        if tcp.dataofs is not None:
            return tcp.dataofs * 4
        # Fallback for synthetic/unbuilt Scapy packets in unit tests
        if tcp.payload:
            return len(tcp) - len(tcp.payload)
        return len(bytes(tcp))
    elif UDP in packet:
        return 8
    return 0


def flow_to_feature_dict(flow) -> dict:
    """Convert a completed or harvested Flow object into a dictionary of 82 features
    with all 6 CICFlowMeter statistical corrections applied."""
    data = flow.get_data()
    # 1. Correct CICFlowMeter's flag counting for CWR
    flag_count = FlagCount(flow)
    data["cwr_flag_count"] = flag_count.count("CWR")

    # 2. Correct header lengths and min seg size to match Java CICFlowMeter transport semantics:
    fwd_headers = [
        get_transport_header_size(p)
        for p, d in flow.packets
        if d == PacketDirection.FORWARD
    ]
    bwd_headers = [
        get_transport_header_size(p)
        for p, d in flow.packets
        if d == PacketDirection.REVERSE
    ]

    if fwd_headers:
        data["fwd_header_len"] = sum(fwd_headers)
        data["fwd_seg_size_min"] = min(fwd_headers)
    else:
        data["fwd_header_len"] = 0
        data["fwd_seg_size_min"] = 0

    if bwd_headers:
        data["bwd_header_len"] = sum(bwd_headers)
    else:
        data["bwd_header_len"] = 0

    # 3. Accurate initial TCP window bytes (correcting cicflowmeter reverse overwrite bug)
    fwd_tcp_wins = [
        p[TCP].window
        for p, d in flow.packets
        if d == PacketDirection.FORWARD and TCP in p
    ]
    bwd_tcp_wins = [
        p[TCP].window
        for p, d in flow.packets
        if d == PacketDirection.REVERSE and TCP in p
    ]
    data["init_fwd_win_byts"] = fwd_tcp_wins[0] if fwd_tcp_wins else 0
    data["init_bwd_win_byts"] = bwd_tcp_wins[0] if bwd_tcp_wins else 0

    # 4. Statistical correction for single-interval IAT lists (fixing cicflowmeter len > 1 bug)
    if len(flow.flow_interarrival_time) == 1:
        val = float(flow.flow_interarrival_time[0])
        data["flow_iat_mean"] = val
        data["flow_iat_max"] = val
        data["flow_iat_min"] = val
        data["flow_iat_std"] = 0.0

    fwd_pkts = [p for p, d in flow.packets if d == PacketDirection.FORWARD]
    if len(fwd_pkts) == 2:
        val = 1e6 * float(fwd_pkts[1].time - fwd_pkts[0].time)
        data["fwd_iat_tot"] = val
        data["fwd_iat_mean"] = val
        data["fwd_iat_max"] = val
        data["fwd_iat_min"] = val
        data["fwd_iat_std"] = 0.0

    bwd_pkts = [p for p, d in flow.packets if d == PacketDirection.REVERSE]
    if len(bwd_pkts) == 2:
        val = 1e6 * float(bwd_pkts[1].time - bwd_pkts[0].time)
        data["bwd_iat_tot"] = val
        data["bwd_iat_mean"] = val
        data["bwd_iat_max"] = val
        data["bwd_iat_min"] = val
        data["bwd_iat_std"] = 0.0

    # 5. Active & Idle statistical correction for single-burst flows
    if len(flow.active) == 1:
        val = float(flow.active[0])
        data["active_mean"] = val
        data["active_max"] = val
        data["active_min"] = val
        data["active_std"] = 0.0

    if len(flow.idle) == 1:
        val = float(flow.idle[0])
        data["idle_mean"] = val
        data["idle_max"] = val
        data["idle_min"] = val
        data["idle_std"] = 0.0

    # 6. Safe rate handling for zero-duration flows
    if data.get("flow_duration", 0) <= 0:
        data["flow_duration"] = 0.0
        data["flow_byts_s"] = 0.0
        data["flow_pkts_s"] = 0.0
        data["fwd_pkts_s"] = 0.0
        data["bwd_pkts_s"] = 0.0

    return data


def extract_flows_from_pcap(pcap_path: Path, output_csv: Path) -> int:
    """Extract flows from PCAP/PCAPNG and write CSV with 82 columns."""
    pcap_path = Path(pcap_path)
    output_csv = Path(output_csv)

    if not pcap_path.exists():
        raise FileNotFoundError(f"Capture file not found: {pcap_path}")
    if pcap_path.stat().st_size == 0:
        raise ValueError(f"Capture file is empty (0 bytes): {pcap_path}")

    flows = {}
    packets_read = 0
    packets_used = 0

    is_pcapng = pcap_path.suffix.lower() in [".pcapng"]

    if is_pcapng:
        try:
            reader = PcapNgReader(str(pcap_path))
        except Exception as exc:
            raise ValueError(f"Malformed PCAPNG file ({exc}): {pcap_path}") from exc
        try:
            for packet in reader:
                packets_read += 1
                if Ether not in packet or IP not in packet:
                    continue
                if TCP not in packet and UDP not in packet:
                    continue

                direction = PacketDirection.FORWARD
                try:
                    key = get_packet_flow_key(packet, direction)
                    flow = flows.get(key)

                    if flow is None:
                        reverse_key = get_packet_flow_key(packet, PacketDirection.REVERSE)
                        if reverse_key in flows:
                            key = reverse_key
                            flow = flows[key]
                            direction = PacketDirection.REVERSE
                        else:
                            flow = Flow(packet, direction)
                            flows[key] = flow
                    elif packet.time < flow.latest_timestamp:
                        continue

                    flow.add_packet(packet, direction)
                    packets_used += 1
                except Exception:
                    continue
        finally:
            reader.close()
    else:
        try:
            reader = RawPcapReader(str(pcap_path))
        except Exception as exc:
            raise ValueError(f"Malformed PCAP file ({exc}): {pcap_path}") from exc
        try:
            for raw_data, metadata in reader:
                packets_read += 1
                try:
                    packet = Ether(raw_data)
                    # Attach authentic PCAP capture timestamp to Scapy packet
                    packet.time = metadata.sec + (metadata.usec / 1_000_000.0)
                except Exception:
                    continue

                if IP not in packet or (TCP not in packet and UDP not in packet):
                    continue

                direction = PacketDirection.FORWARD
                try:
                    key = get_packet_flow_key(packet, direction)
                    flow = flows.get(key)

                    if flow is None:
                        reverse_key = get_packet_flow_key(packet, PacketDirection.REVERSE)
                        reverse_flow = flows.get(reverse_key)
                        if reverse_flow is not None:
                            key = reverse_key
                            flow = reverse_flow
                            direction = PacketDirection.REVERSE
                        else:
                            flow = Flow(packet, direction)
                            flows[key] = flow
                    elif packet.time < flow.latest_timestamp:
                        continue

                    flow.add_packet(packet, direction)
                    packets_used += 1
                except Exception:
                    continue
        finally:
            reader.close()

    rows = []
    for flow in flows.values():
        try:
            data = flow_to_feature_dict(flow)
            rows.append(data)
        except Exception:
            continue

    if not rows:
        raise ValueError(f"No valid IP/transport flows found in capture: {pcap_path}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python extract_pcap_flows.py <input_pcap> <output_csv>")
        sys.exit(1)

    input_p = Path(sys.argv[1])
    output_p = Path(sys.argv[2])
    count = extract_flows_from_pcap(input_p, output_p)
    print(f"Extracted {count} flows to {output_p}")
