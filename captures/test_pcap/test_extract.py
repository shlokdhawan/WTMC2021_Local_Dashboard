import csv
from pathlib import Path

from scapy.layers.l2 import Ether
from scapy.utils import RawPcapReader
from scapy.layers.inet import IP, TCP, UDP

from cicflowmeter.features.flag_count import FlagCount
from cicflowmeter.flow import Flow, get_packet_flow_key
from cicflowmeter.features.context import PacketDirection

BASE = Path(__file__).resolve().parent
PCAP = BASE / "initial_test.pcap"
OUTPUT = BASE / "flows_extracted.csv"

if not PCAP.exists():
    raise FileNotFoundError(f"Capture not found: {PCAP}")

flows = {}
packets_read = 0
packets_used = 0

reader = RawPcapReader(str(PCAP))

try:
    if reader.linktype != 1:
        raise RuntimeError(
            f"Expected Ethernet link type 1, got {reader.linktype}"
        )

    for raw_data, metadata in reader:
        packets_read += 1

        try:
            packet = Ether(raw_data)
        except Exception:
            continue

        if IP not in packet or (TCP not in packet and UDP not in packet):
            continue

        direction = PacketDirection.FORWARD

        try:
            key = get_packet_flow_key(packet, direction)
            flow = flows.get(key)

            if flow is None:
                reverse_key = get_packet_flow_key(
                    packet, PacketDirection.REVERSE
                )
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
        data = flow.get_data()

        # Correct CICFlowMeter's incorrect CWR assignment.
        flag_count = FlagCount(flow)
        data["cwr_flag_count"] = flag_count.count("CWR")

        rows.append(data)
    except Exception:
        continue

if rows:
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

print(f"Packets read: {packets_read}")
print(f"TCP/UDP packets added to flows: {packets_used}")
print(f"Flows extracted: {len(rows)}")
print(f"Output: {OUTPUT}")
print(f"Output bytes: {OUTPUT.stat().st_size if OUTPUT.exists() else 0}")

if not rows:
    raise RuntimeError("No flows extracted; output was not generated.")