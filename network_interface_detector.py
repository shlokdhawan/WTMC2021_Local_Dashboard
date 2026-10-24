"""
network_interface_detector.py
==============================
Active Network Interface Detection & Classification for GreenCyber IDS.

Determines the likely active physical network interface on Windows (and POSIX fallback)
using operating-system routing tables, local IP binding, and adapter metadata.
Distinguishes physical Wi-Fi / Ethernet adapters from loopback, Wi-Fi Direct,
VPN tunnels, Bluetooth, and Npcap virtual filter drivers.
"""

from dataclasses import dataclass, field
from enum import Enum
import ipaddress
import re
import socket
import subprocess
import sys
from typing import Dict, List, Optional, Tuple


class DetectionStatus(str, Enum):
    CONFIDENT = "CONFIDENT"
    AMBIGUOUS = "AMBIGUOUS"
    VPN_DETECTED = "VPN_DETECTED"
    NO_ROUTE = "NO_ROUTE"
    ERROR = "ERROR"


class AdapterType(str, Enum):
    WIFI = "Wi-Fi (Physical)"
    ETHERNET = "Ethernet (Physical)"
    VPN = "VPN / Encrypted Tunnel"
    VIRTUAL = "Virtual Adapter"
    FILTER_DRIVER = "Filter Driver"
    LOOPBACK = "Loopback"
    BLUETOOTH = "Bluetooth"
    UNKNOWN = "Unknown Adapter"


# Keywords for adapter classification (case-insensitive)
_FILTER_DRIVER_KEYWORDS = [
    "filter driver",
    "lightweight filter",
    "packet scheduler",
    "npcap packet driver",
    "wfp 802.3",
    "wfp native mac",
    "virtual wifi filter driver",
    "native wifi filter driver",
    "qos packet scheduler",
]

_VIRTUAL_KEYWORDS = [
    "wi-fi direct virtual",
    "virtual adapter",
    "hyper-v",
    "vmware",
    "virtualbox",
    "vethernet",
    "teredo",
    "ip-https",
    "6to4",
    "pseudo-interface",
    "wan miniport",
    "host-only",
    "default switch",
    "ndiswan",
]

_VPN_KEYWORDS = [
    "vpn",
    "wireguard",
    "tun",
    "tap",
    "openvpn",
    "cisco",
    "tailscale",
    "zerotier",
    "nordvpn",
    "protonvpn",
    "expressvpn",
    "surfshark",
    "fortinet",
    "globalprotect",
    "anyconnect",
    "wintun",
    "tap-windows",
]

_BLUETOOTH_KEYWORDS = [
    "bluetooth",
    "bthpan",
]

_WIFI_KEYWORDS = [
    "wi-fi",
    "wifi",
    "wireless",
    "802.11",
    "wlan",
    "mediatek wi-fi",
    "intel(r) wi-fi",
    "realtek 88",
    "qualcomm",
    "atheros",
    "centrino",
]

_ETHERNET_KEYWORDS = [
    "ethernet",
    "lan",
    "gigabit",
    "fast ethernet",
    "realtek pcie",
    "intel(r) ethernet",
    "killer e",
    "broadcom",
    "marvell yukon",
    "controller l8",
]


def is_usable_ipv4(ip: str) -> bool:
    """Check if an IP string is a usable, non-loopback, non-APIPA IPv4 address."""
    if not ip or not isinstance(ip, str):
        return False
    try:
        addr = ipaddress.IPv4Address(ip.strip())
        return not (
            addr.is_loopback
            or addr.is_link_local  # 169.254.x.x (APIPA)
            or addr.is_multicast
            or addr.is_unspecified  # 0.0.0.0
            or addr.is_reserved
        )
    except Exception:
        return False


def classify_adapter(name: str, description: str, ips: Optional[List[str]] = None) -> Tuple[AdapterType, bool, bool]:
    """Classify a network adapter by name, description, and assigned IPs.

    Returns:
        (adapter_type, is_physical, is_filter_driver)
    """
    text = f"{name or ''} {description or ''}".lower()
    ips = ips or []

    # 1. Loopback
    if "loopback" in text or any(ip in ("127.0.0.1", "::1") for ip in ips):
        return AdapterType.LOOPBACK, False, False

    # 2. Filter Drivers (e.g. Npcap lightweight packet filters)
    if any(kw in text for kw in _FILTER_DRIVER_KEYWORDS):
        return AdapterType.FILTER_DRIVER, False, True

    # 3. Virtual Adapters (Wi-Fi Direct, Hyper-V, VMware, WAN miniports)
    if any(kw in text for kw in _VIRTUAL_KEYWORDS):
        return AdapterType.VIRTUAL, False, False

    # 4. VPN / Tunnels
    if any(kw in text for kw in _VPN_KEYWORDS):
        return AdapterType.VPN, False, False

    # 5. Bluetooth
    if any(kw in text for kw in _BLUETOOTH_KEYWORDS):
        return AdapterType.BLUETOOTH, False, False

    # 6. Physical Wi-Fi
    if any(kw in text for kw in _WIFI_KEYWORDS):
        return AdapterType.WIFI, True, False

    # 7. Physical Ethernet
    if any(kw in text for kw in _ETHERNET_KEYWORDS):
        return AdapterType.ETHERNET, True, False

    # Fallback: if it has a usable IPv4 address and no virtual signs, treat as unknown physical
    has_ip = any(is_usable_ipv4(ip) for ip in ips)
    if has_ip:
        return AdapterType.UNKNOWN, True, False

    return AdapterType.UNKNOWN, False, False


def get_active_kernel_ip(target: str = "8.8.8.8", port: int = 80) -> Optional[str]:
    """Query the OS kernel routing table for the local outgoing IPv4 address.
    Uses UDP connect which inspects the kernel route cache without transmitting packets.
    """
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((target, port))
        ip = s.getsockname()[0]
        s.close()
        if is_usable_ipv4(ip):
            return ip
    except Exception:
        pass
    return None


def get_windows_default_routes() -> List[Dict]:
    """Query Windows routing table for 0.0.0.0/0 default routes via `route print 0.0.0.0`."""
    routes: List[Dict] = []
    if not sys.platform.startswith("win"):
        return routes

    try:
        res = subprocess.run(
            ["route", "print", "0.0.0.0"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 5 and parts[0] == "0.0.0.0" and parts[1] == "0.0.0.0":
                    gateway = parts[2]
                    interface_ip = parts[3]
                    try:
                        metric = int(parts[4])
                    except ValueError:
                        metric = 9999
                    if is_usable_ipv4(interface_ip):
                        routes.append({
                            "destination": "0.0.0.0",
                            "gateway": gateway,
                            "interface_ip": interface_ip,
                            "metric": metric,
                        })
    except Exception:
        pass

    # Sort routes by metric ascending (lower metric = higher priority)
    routes.sort(key=lambda r: r.get("metric", 9999))
    return routes


def enrich_interface_metadata(iface: Dict) -> Dict:
    """Enrich raw interface dictionary with classification flags and clean metadata."""
    name = iface.get("name", "")
    desc = iface.get("description", "")
    raw_ips = iface.get("ips", [])
    ips = [raw_ips] if isinstance(raw_ips, str) else list(raw_ips)

    adapter_type, is_physical, is_filter_driver = classify_adapter(name, desc, ips)
    usable_ips = [ip for ip in ips if is_usable_ipv4(ip)]

    enriched = dict(iface)
    enriched["ips"] = ips
    enriched["usable_ips"] = usable_ips
    enriched["adapter_type"] = adapter_type.value
    enriched["adapter_category"] = adapter_type.name
    enriched["is_physical"] = is_physical
    enriched["is_filter_driver"] = is_filter_driver
    return enriched


def sort_interfaces_by_relevance(interfaces: List[Dict], active_interface_id: Optional[str] = None) -> List[Dict]:
    """Sort interfaces for clean display in UI:
    1. Active/Preselected interface first
    2. Physical Wi-Fi / Ethernet with usable IPv4
    3. VPN interfaces with usable IPv4
    4. Other interfaces with usable IPv4
    5. Physical interfaces without usable IPv4
    6. Virtual adapters & filter drivers
    7. Loopback adapters
    """
    def _rank(iface):
        if active_interface_id and iface.get("id") == active_interface_id:
            return 0
        cat = iface.get("adapter_category", "")
        has_usable_ip = bool(iface.get("usable_ips"))
        is_physical = iface.get("is_physical", False)
        is_filter = iface.get("is_filter_driver", False)

        if is_physical and has_usable_ip:
            return 1
        if cat == "VPN" and has_usable_ip:
            return 2
        if has_usable_ip:
            return 3
        if is_physical:
            return 4
        if not is_filter and cat != "LOOPBACK":
            return 5
        if is_filter:
            return 6
        return 7

    return sorted(interfaces, key=_rank)


def match_scapy_interface(
    target_id: Optional[str] = None,
    target_ip: Optional[str] = None,
    target_name: Optional[str] = None,
    interfaces: Optional[List[Dict]] = None,
) -> Optional[Dict]:
    """Match target interface identifier, IP, or name to a discovered Scapy interface dict."""
    if not interfaces:
        return None

    # Tier 1: Exact match by device ID (e.g. \\Device\\NPF_{GUID})
    if target_id:
        target_id_clean = target_id.strip()
        for iface in interfaces:
            if iface.get("id") == target_id_clean or iface.get("pcap_name") == target_id_clean:
                return iface

    # Tier 2: Match by usable IPv4
    if target_ip:
        target_ip_clean = target_ip.strip()
        for iface in interfaces:
            ips = iface.get("ips", [])
            if isinstance(ips, str):
                ips = [ips]
            if target_ip_clean in ips:
                return iface

    # Tier 3: Match by name
    if target_name:
        target_name_lower = target_name.strip().lower()
        for iface in interfaces:
            name = (iface.get("name") or "").strip().lower()
            desc = (iface.get("description") or "").strip().lower()
            if target_name_lower == name or target_name_lower in desc:
                return iface

    return None


def detect_active_network_interface(
    interfaces: Optional[List[Dict]] = None,
    os_routes: Optional[List[Dict]] = None,
    active_kernel_ip: Optional[str] = None,
    scapy_default_route: Optional[Dict] = None,
    query_host: bool = True,
    *,
    discovered_interfaces: Optional[List[Dict]] = None,
    default_route_hint: Optional[Dict] = None,
) -> Dict:
    """Determine the active network interface and evaluate confidence or ambiguity.

    Parameters
    ----------
    interfaces : Optional[List[Dict]]
        List of all enumerated network interfaces.
    os_routes : Optional[List[Dict]]
        Optional pre-fetched OS default routes (defaults to querying Windows if query_host=True).
    active_kernel_ip : Optional[str]
        Optional pre-fetched active kernel routing IP (defaults to querying UDP connect if query_host=True).
    scapy_default_route : Optional[Dict]
        Optional default route from Scapy ('interface_id', 'local_ip', 'gateway_ip').
    query_host : bool
        If True, queries OS when routes/kernel IP are not supplied. If False, avoids system calls.

    Returns
    -------
    Dict containing:
        - status: DetectionStatus value
        - selected_interface: Dict of best matched interface (or None)
        - interface_name: str
        - interface_type: str
        - local_ip: Optional[str]
        - gateway_ip: Optional[str]
        - explanation: str
        - warnings: List[str]
        - candidate_interfaces: List[Dict]
        - all_interfaces: List[Dict]
    """
    if interfaces is None:
        interfaces = discovered_interfaces or []
    if scapy_default_route is None:
        scapy_default_route = default_route_hint

    if not interfaces:
        return {
            "status": DetectionStatus.NO_ROUTE.value,
            "selected_interface": None,
            "interface_name": "None",
            "interface_type": "No Interface",
            "local_ip": None,
            "gateway_ip": None,
            "explanation": "No network interfaces were enumerated by the system driver.",
            "warnings": ["No available network adapters discovered on host."],
            "candidate_interfaces": [],
            "all_interfaces": [],
        }

    # Enrich all interfaces with adapter classification
    enriched_all = [enrich_interface_metadata(i) for i in interfaces]

    # Fetch OS routes and active kernel IP if not supplied and query_host is True
    if query_host:
        if os_routes is None:
            os_routes = get_windows_default_routes()
        if active_kernel_ip is None:
            active_kernel_ip = get_active_kernel_ip()
    else:
        if os_routes is None:
            os_routes = []

    warnings: List[str] = []

    # Segregate interfaces:
    # Physical candidates: physical Wi-Fi or Ethernet with usable IPv4, excluding filter drivers
    physical_candidates = [
        i for i in enriched_all
        if i["is_physical"] and not i["is_filter_driver"] and i["usable_ips"]
    ]

    # VPN adapters with usable IPs
    vpn_candidates = [
        i for i in enriched_all
        if i["adapter_category"] == "VPN" and i["usable_ips"]
    ]

    # Check if any active default route or active kernel IP points to a VPN
    vpn_on_route = False
    if vpn_candidates:
        vpn_ips = {ip for v in vpn_candidates for ip in v["usable_ips"]}
        if os_routes:
            for r in os_routes:
                if r.get("interface_ip") in vpn_ips:
                    vpn_on_route = True
                    break
        if active_kernel_ip and active_kernel_ip in vpn_ips:
            vpn_on_route = True

    # Check for VPN Detection Ambiguity
    if vpn_on_route:
        warnings.append(
            "An active VPN tunnel route was detected. Network packets may be encrypted or encapsulated. "
            "Please explicitly select whether you wish to capture traffic on the physical adapter or the VPN tunnel."
        )
        return {
            "status": DetectionStatus.VPN_DETECTED.value,
            "selected_interface": None,
            "interface_name": "VPN Active (Ambiguous Target)",
            "interface_type": AdapterType.VPN.value,
            "local_ip": (os_routes[0].get("interface_ip") if os_routes else active_kernel_ip),
            "gateway_ip": os_routes[0].get("gateway") if os_routes else None,
            "explanation": "Active default route is routed through a VPN tunnel adapter. Manual selection is required.",
            "warnings": warnings,
            "candidate_interfaces": vpn_candidates + physical_candidates,
            "all_interfaces": enriched_all,
        }

    # Match by OS default routes
    matched_by_route: List[Tuple[Dict, Dict]] = []  # (iface, route)
    if os_routes:
        for r in os_routes:
            r_ip = r.get("interface_ip")
            for iface in physical_candidates:
                if r_ip in iface["usable_ips"]:
                    matched_by_route.append((iface, r))
                    break

    # If multiple distinct physical adapters have active default routes
    if len(matched_by_route) > 1:
        metrics = [r.get("metric", 9999) for _, r in matched_by_route]
        sorted_by_metric = sorted(matched_by_route, key=lambda x: x[1].get("metric", 9999))
        metric_diff = sorted_by_metric[1][1].get("metric", 9999) - sorted_by_metric[0][1].get("metric", 9999)

        # If identical metrics or difference between top two metrics is <= 5, mark as ambiguous
        if metric_diff <= 5:
            warnings.append(
                f"Multiple active physical default routes detected with competing metrics "
                f"({', '.join(str(m) for m in metrics)}). Manual interface selection is required."
            )
            return {
                "status": DetectionStatus.AMBIGUOUS.value,
                "selected_interface": None,
                "interface_name": "Multiple Active Routes",
                "interface_type": "Ambiguous",
                "local_ip": None,
                "gateway_ip": None,
                "explanation": (
                    f"Detected {len(matched_by_route)} competing physical network routes. "
                    "Automatic selection cannot determine target interface with certainty."
                ),
                "warnings": warnings,
                "candidate_interfaces": [item[0] for item in matched_by_route],
                "all_interfaces": enriched_all,
            }

    # If exactly one physical adapter matched by route (or strictly lowest metric)
    if matched_by_route:
        best_iface, best_route = matched_by_route[0]
        gw = best_route.get("gateway", "Unknown")
        local_ip = best_route.get("interface_ip", best_iface["usable_ips"][0])
        metric = best_route.get("metric", "")

        return {
            "status": DetectionStatus.CONFIDENT.value,
            "selected_interface": best_iface,
            "interface_name": best_iface.get("name", "Unknown"),
            "interface_type": best_iface.get("adapter_type", "Unknown"),
            "local_ip": local_ip,
            "gateway_ip": gw,
            "explanation": (
                f"Active OS default route ({gw}, metric {metric}) verified on "
                f"{best_iface.get('adapter_type')} with local IPv4 {local_ip}."
            ),
            "warnings": warnings,
            "candidate_interfaces": [best_iface],
            "all_interfaces": enriched_all,
        }

    # Fallback Tier: Active kernel IP match
    if active_kernel_ip:
        matched_by_kernel = [
            i for i in physical_candidates
            if active_kernel_ip in i["usable_ips"]
        ]
        if len(matched_by_kernel) == 1:
            best_iface = matched_by_kernel[0]
            return {
                "status": DetectionStatus.CONFIDENT.value,
                "selected_interface": best_iface,
                "interface_name": best_iface.get("name", "Unknown"),
                "interface_type": best_iface.get("adapter_type", "Unknown"),
                "local_ip": active_kernel_ip,
                "gateway_ip": None,
                "explanation": (
                    f"Active socket kernel route verified on {best_iface.get('adapter_type')} "
                    f"bound to local IPv4 {active_kernel_ip}."
                ),
                "warnings": warnings,
                "candidate_interfaces": [best_iface],
                "all_interfaces": enriched_all,
            }

    # Fallback Tier: Scapy default route match
    if scapy_default_route:
        scapy_id = scapy_default_route.get("interface_id")
        scapy_ip = scapy_default_route.get("local_ip")
        for iface in physical_candidates:
            if iface.get("id") == scapy_id or (scapy_ip and scapy_ip in iface["usable_ips"]):
                return {
                    "status": DetectionStatus.CONFIDENT.value,
                    "selected_interface": iface,
                    "interface_name": iface.get("name", "Unknown"),
                    "interface_type": iface.get("adapter_type", "Unknown"),
                    "local_ip": scapy_ip or iface["usable_ips"][0],
                    "gateway_ip": scapy_default_route.get("gateway_ip"),
                    "explanation": (
                        f"Scapy route table verified {iface.get('adapter_type')} "
                        f"as default outgoing interface (IP {scapy_ip})."
                    ),
                    "warnings": warnings,
                    "candidate_interfaces": [iface],
                    "all_interfaces": enriched_all,
                }

    # If only one physical candidate has a usable IP across the whole system
    if len(physical_candidates) == 1:
        sole_iface = physical_candidates[0]
        return {
            "status": DetectionStatus.CONFIDENT.value,
            "selected_interface": sole_iface,
            "interface_name": sole_iface.get("name", "Unknown"),
            "interface_type": sole_iface.get("adapter_type", "Unknown"),
            "local_ip": sole_iface["usable_ips"][0],
            "gateway_ip": None,
            "explanation": (
                f"Single active physical adapter detected on host: "
                f"{sole_iface.get('adapter_type')} with local IPv4 {sole_iface['usable_ips'][0]}."
            ),
            "warnings": warnings,
            "candidate_interfaces": [sole_iface],
            "all_interfaces": enriched_all,
        }

    # If multiple physical candidates exist but no default route or active IP matches
    if len(physical_candidates) > 1:
        warnings.append("Multiple physical adapters detected with usable IPs, but no active default route confirmed.")
        return {
            "status": DetectionStatus.AMBIGUOUS.value,
            "selected_interface": None,
            "interface_name": "Multiple Adapters Available",
            "interface_type": "Ambiguous",
            "local_ip": None,
            "gateway_ip": None,
            "explanation": "Multiple physical network adapters have IP addresses, but no default gateway route was confirmed.",
            "warnings": warnings,
            "candidate_interfaces": physical_candidates,
            "all_interfaces": enriched_all,
        }

    # No usable physical route found
    return {
        "status": DetectionStatus.NO_ROUTE.value,
        "selected_interface": None,
        "interface_name": "Disconnected / No Route",
        "interface_type": "No Active Route",
        "local_ip": None,
        "gateway_ip": None,
        "explanation": "No active physical network adapter with a valid IPv4 gateway route was detected.",
        "warnings": ["Host appears offline or disconnected from a local gateway."],
        "candidate_interfaces": [],
        "all_interfaces": enriched_all,
    }
