import csv
import sys
from pathlib import Path

from scapy.layers.l2 import Ether
from scapy.utils import PcapNgReader
from scapy.layers.inet import IP, TCP, UDP

from cicflowmeter.features.flag_count import FlagCount
from cicflowmeter.flow import Flow, get_packet_flow_key
from cicflowmeter.features.context import PacketDirection

PCAP = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("captures/live/wifi_test.pcapng")
)

OUTPUT = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path("captures/live/live_flows.csv")
)

if not PCAP.exists():
    raise FileNotFoundError(f"Capture not found: {PCAP}")

flows = {}
packets_read = 0
packets_used = 0

with PcapNgReader(str(PCAP)) as reader:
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
                reverse_key = get_packet_flow_key(
                    packet, PacketDirection.REVERSE
                )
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

rows = []
for flow in flows.values():
    try:
        data = flow.get_data()
        data["cwr_flag_count"] = FlagCount(flow).count("CWR")
        rows.append(data)
    except Exception:
        continue

if not rows:
    raise RuntimeError("No flows extracted; output was not generated.")

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("Packets read:", packets_read)
print("TCP/UDP packets added to flows:", packets_used)
print("Flows extracted:", len(rows))
print("Output:", OUTPUT.resolve())
print("Output bytes:", OUTPUT.stat().st_size)
