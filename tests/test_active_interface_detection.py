"""
tests/test_active_interface_detection.py
========================================
Comprehensive Unit and Integration Tests for GreenCyber Active Network Interface Detection.

Covers all required scenarios:
1. Correct detection of an active Wi-Fi interface (CONFIDENT)
2. Correct detection of active Ethernet (CONFIDENT)
3. Preference for active default route over first Scapy interface
4. Multiple adapters and virtual/filter interface segregation
5. Ambiguous default routes (competing metrics / multiple active routes)
6. VPN detection and encryption uncertainty handling
7. Missing IP or missing route information (NO_ROUTE)
8. Scapy interface matching (by GUID device ID, IP, and adapter name)
9. Explicit Start requirement (interface detection never starts capture)
10. Recheck availability before starting capture (disappearance error handling)
11. Manual override and refresh behavior in Streamlit UI (AppTest)
"""

from pathlib import Path
import sys
from typing import Dict, List
from unittest.mock import patch, MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from network_interface_detector import (
    AdapterType,
    DetectionStatus,
    classify_adapter,
    detect_active_network_interface,
    enrich_interface_metadata,
    is_usable_ipv4,
    match_scapy_interface,
    sort_interfaces_by_relevance,
)
from live_capture_manager import CaptureState, LiveCaptureManager


# ── Fixtures: Mock Network Interface Sets ──────────────────────────────────────


@pytest.fixture
def mock_interfaces_catalog() -> List[Dict]:
    """Simulated host interface list featuring physical, virtual, filter, VPN, and loopback."""
    return [
        {
            "id": "\\Device\\NPF_{11111111-0000-0000-0000-000000000001}",
            "name": "Wi-Fi-Virtual WiFi Filter Driver-0000",
            "description": "Virtual WiFi Filter Driver",
            "pcap_name": "\\Device\\NPF_{11111111-0000-0000-0000-000000000001}",
            "ips": [],
            "mac": "00:00:00:00:00:00",
            "is_loopback": False,
        },
        {
            "id": "\\Device\\NPF_{22222222-0000-0000-0000-000000000002}",
            "name": "Local Area Connection* 1",
            "description": "Microsoft Wi-Fi Direct Virtual Adapter",
            "pcap_name": "\\Device\\NPF_{22222222-0000-0000-0000-000000000002}",
            "ips": ["169.254.12.34"],  # APIPA (non-usable)
            "mac": "02:11:22:33:44:55",
            "is_loopback": False,
        },
        {
            "id": "\\Device\\NPF_{33333333-0000-0000-0000-000000000003}",
            "name": "Wi-Fi",
            "description": "MediaTek Wi-Fi 6 MT7921 Wireless LAN Card",
            "pcap_name": "\\Device\\NPF_{33333333-0000-0000-0000-000000000003}",
            "ips": ["192.168.29.63"],
            "mac": "a0:29:42:04:f1:2d",
            "is_loopback": False,
        },
        {
            "id": "\\Device\\NPF_{44444444-0000-0000-0000-000000000004}",
            "name": "Ethernet",
            "description": "Realtek PCIe GbE Family Controller",
            "pcap_name": "\\Device\\NPF_{44444444-0000-0000-0000-000000000004}",
            "ips": ["10.0.0.150"],
            "mac": "b4:2e:99:11:22:33",
            "is_loopback": False,
        },
        {
            "id": "\\Device\\NPF_{55555555-0000-0000-0000-000000000005}",
            "name": "WireGuard Tunnel",
            "description": "WireGuard VPN Adapter",
            "pcap_name": "\\Device\\NPF_{55555555-0000-0000-0000-000000000005}",
            "ips": ["10.8.0.2"],
            "mac": "",
            "is_loopback": False,
        },
        {
            "id": "\\Device\\NPF_{66666666-0000-0000-0000-000000000006}",
            "name": "Loopback",
            "description": "Software Loopback Interface 1",
            "pcap_name": "\\Device\\NPF_{66666666-0000-0000-0000-000000000006}",
            "ips": ["127.0.0.1"],
            "mac": "",
            "is_loopback": True,
        },
    ]


# ── Suite 1: Correct Detection of Physical Interfaces ─────────────────────────


class TestPhysicalInterfaceDetection:
    """Verify correct, confident detection of physical Wi-Fi and Ethernet adapters."""

    def test_detect_active_wifi_interface(self, mock_interfaces_catalog):
        routes = [{
            "destination": "0.0.0.0",
            "gateway": "192.168.29.1",
            "interface_ip": "192.168.29.63",
            "metric": 35,
        }]

        result = detect_active_network_interface(
            interfaces=mock_interfaces_catalog,
            os_routes=routes,
            active_kernel_ip="192.168.29.63",
            query_host=False,
        )

        assert result["status"] == DetectionStatus.CONFIDENT.value
        assert result["selected_interface"] is not None
        assert result["selected_interface"]["id"] == "\\Device\\NPF_{33333333-0000-0000-0000-000000000003}"
        assert result["interface_name"] == "Wi-Fi"
        assert result["interface_type"] == AdapterType.WIFI.value
        assert result["local_ip"] == "192.168.29.63"
        assert result["gateway_ip"] == "192.168.29.1"
        assert "Active OS default route" in result["explanation"]
        assert len(result["candidate_interfaces"]) == 1

    def test_detect_active_ethernet_interface(self, mock_interfaces_catalog):
        routes = [{
            "destination": "0.0.0.0",
            "gateway": "10.0.0.1",
            "interface_ip": "10.0.0.150",
            "metric": 15,
        }]

        result = detect_active_network_interface(
            interfaces=mock_interfaces_catalog,
            os_routes=routes,
            active_kernel_ip="10.0.0.150",
            query_host=False,
        )

        assert result["status"] == DetectionStatus.CONFIDENT.value
        assert result["selected_interface"] is not None
        assert result["selected_interface"]["id"] == "\\Device\\NPF_{44444444-0000-0000-0000-000000000004}"
        assert result["interface_name"] == "Ethernet"
        assert result["interface_type"] == AdapterType.ETHERNET.value
        assert result["local_ip"] == "10.0.0.150"
        assert result["gateway_ip"] == "10.0.0.1"

    def test_preference_for_active_default_route_over_first_interface(self, mock_interfaces_catalog):
        """Do not assume that the first Scapy interface is the correct one.
        First interface in mock catalog is a virtual filter driver with no IP.
        The algorithm must select the active physical interface with the default route.
        """
        assert mock_interfaces_catalog[0]["name"] == "Wi-Fi-Virtual WiFi Filter Driver-0000"

        routes = [{
            "destination": "0.0.0.0",
            "gateway": "192.168.29.1",
            "interface_ip": "192.168.29.63",
            "metric": 35,
        }]

        result = detect_active_network_interface(
            interfaces=mock_interfaces_catalog,
            os_routes=routes,
            query_host=False,
        )

        assert result["selected_interface"]["id"] != mock_interfaces_catalog[0]["id"]
        assert result["selected_interface"]["id"] == "\\Device\\NPF_{33333333-0000-0000-0000-000000000003}"


# ── Suite 2: Multiple Adapters and Virtual Interface Segregation ──────────────


class TestVirtualAndFilterDriverSegregation:
    """Verify that virtual adapters, filter drivers, APIPA, and loopback are classified and segregated."""

    def test_usable_ipv4_classification(self):
        assert is_usable_ipv4("192.168.1.100") is True
        assert is_usable_ipv4("10.0.0.5") is True
        assert is_usable_ipv4("172.16.0.2") is True
        # APIPA link-local must be rejected
        assert is_usable_ipv4("169.254.12.34") is False
        # Loopback must be rejected
        assert is_usable_ipv4("127.0.0.1") is False
        # Multicast must be rejected
        assert is_usable_ipv4("224.0.0.1") is False
        # Unspecified must be rejected
        assert is_usable_ipv4("0.0.0.0") is False
        assert is_usable_ipv4("") is False
        assert is_usable_ipv4(None) is False

    def test_adapter_type_classification(self):
        # Filter driver
        t, is_p, is_f = classify_adapter("Wi-Fi-Virtual WiFi Filter Driver", "Packet Scheduler")
        assert t == AdapterType.FILTER_DRIVER
        assert is_p is False
        assert is_f is True

        # Virtual Wi-Fi Direct
        t, is_p, is_f = classify_adapter("Local Area Connection* 1", "Microsoft Wi-Fi Direct Virtual Adapter")
        assert t == AdapterType.VIRTUAL
        assert is_p is False
        assert is_f is False

        # Physical Wi-Fi
        t, is_p, is_f = classify_adapter("Wi-Fi", "Intel(R) Wi-Fi 6 AX200 160MHz")
        assert t == AdapterType.WIFI
        assert is_p is True
        assert is_f is False

        # Physical Ethernet
        t, is_p, is_f = classify_adapter("Ethernet", "Realtek PCIe GbE Family Controller")
        assert t == AdapterType.ETHERNET
        assert is_p is True
        assert is_f is False

        # VPN
        t, is_p, is_f = classify_adapter("wg0", "WireGuard Tunnel Adapter")
        assert t == AdapterType.VPN
        assert is_p is False

        # Loopback
        t, is_p, is_f = classify_adapter("Loopback", "Software Loopback Interface", ["127.0.0.1"])
        assert t == AdapterType.LOOPBACK
        assert is_p is False

    def test_sort_interfaces_by_relevance(self, mock_interfaces_catalog):
        enriched = [enrich_interface_metadata(i) for i in mock_interfaces_catalog]
        sorted_ifs = sort_interfaces_by_relevance(enriched)

        # Physical adapters with usable IPv4 must come first
        assert sorted_ifs[0]["is_physical"] is True
        assert bool(sorted_ifs[0]["usable_ips"]) is True

        # Virtual and filter drivers must be sorted towards the bottom
        last_types = [i["adapter_category"] for i in sorted_ifs[-3:]]
        assert "FILTER_DRIVER" in last_types or "LOOPBACK" in last_types or "VIRTUAL" in last_types


# ── Suite 3: Ambiguity, VPN, and Missing Route Handling ───────────────────────


class TestAmbiguityAndUncertaintyHandling:
    """Verify uncertainty detection: multiple competing routes, VPN tunnels, and missing info."""

    def test_ambiguous_default_routes_with_identical_metrics(self, mock_interfaces_catalog):
        """When multiple physical adapters have default routes with equal metrics, do NOT silently guess."""
        routes = [
            {"destination": "0.0.0.0", "gateway": "192.168.29.1", "interface_ip": "192.168.29.63", "metric": 25},
            {"destination": "0.0.0.0", "gateway": "10.0.0.1", "interface_ip": "10.0.0.150", "metric": 25},
        ]

        result = detect_active_network_interface(
            interfaces=mock_interfaces_catalog,
            os_routes=routes,
            active_kernel_ip=None,
            query_host=False,
        )

        assert result["status"] == DetectionStatus.AMBIGUOUS.value
        assert result["selected_interface"] is None
        assert "competing physical network routes" in result["explanation"]
        assert len(result["candidate_interfaces"]) == 2
        assert len(result["warnings"]) > 0

    def test_ambiguous_default_routes_with_close_metrics(self, mock_interfaces_catalog):
        """When multiple physical adapters have routes with metrics differing by <= 5."""
        routes = [
            {"destination": "0.0.0.0", "gateway": "10.0.0.1", "interface_ip": "10.0.0.150", "metric": 25},
            {"destination": "0.0.0.0", "gateway": "192.168.29.1", "interface_ip": "192.168.29.63", "metric": 28},
        ]

        result = detect_active_network_interface(
            interfaces=mock_interfaces_catalog,
            os_routes=routes,
            active_kernel_ip=None,
            query_host=False,
        )

        assert result["status"] == DetectionStatus.AMBIGUOUS.value
        assert result["selected_interface"] is None

    def test_multiple_physical_adapters_without_route_information(self, mock_interfaces_catalog):
        """Multiple physical adapters have usable IPs but no active default route is known."""
        result = detect_active_network_interface(
            interfaces=mock_interfaces_catalog,
            os_routes=[],
            active_kernel_ip=None,
            query_host=False,
        )

        assert result["status"] == DetectionStatus.AMBIGUOUS.value
        assert result["selected_interface"] is None
        assert "Multiple physical network adapters have IP addresses" in result["explanation"]
        assert len(result["candidate_interfaces"]) == 2

    def test_vpn_detection_uncertainty(self, mock_interfaces_catalog):
        """When an active default route points to a VPN tunnel, require manual selection."""
        routes = [
            {"destination": "0.0.0.0", "gateway": "10.8.0.1", "interface_ip": "10.8.0.2", "metric": 10},
        ]

        result = detect_active_network_interface(
            interfaces=mock_interfaces_catalog,
            os_routes=routes,
            active_kernel_ip="10.8.0.2",
            query_host=False,
        )

        assert result["status"] == DetectionStatus.VPN_DETECTED.value
        assert result["selected_interface"] is None
        assert "VPN" in result["explanation"]
        assert any("encrypted or encapsulated" in w for w in result["warnings"])
        # Candidates must include both VPN and physical interfaces for user selection
        candidate_ids = [c["id"] for c in result["candidate_interfaces"]]
        assert "\\Device\\NPF_{55555555-0000-0000-0000-000000000005}" in candidate_ids

    def test_missing_ip_and_missing_route_information(self):
        """When no routes exist and adapters have no usable IP addresses."""
        disconnected_interfaces = [
            {
                "id": "\\Device\\NPF_{11111111-0000-0000-0000-000000000001}",
                "name": "Ethernet",
                "description": "Realtek PCIe GbE Family Controller",
                "pcap_name": "\\Device\\NPF_{11111111-0000-0000-0000-000000000001}",
                "ips": [],
                "mac": "00:11:22:33:44:55",
                "is_loopback": False,
            },
            {
                "id": "\\Device\\NPF_{22222222-0000-0000-0000-000000000002}",
                "name": "Wi-Fi",
                "description": "Intel Wi-Fi",
                "pcap_name": "\\Device\\NPF_{22222222-0000-0000-0000-000000000002}",
                "ips": ["169.254.55.66"],  # APIPA only
                "mac": "aa:bb:cc:dd:ee:ff",
                "is_loopback": False,
            },
        ]

        result = detect_active_network_interface(
            interfaces=disconnected_interfaces,
            os_routes=[],
            active_kernel_ip=None,
            query_host=False,
        )

        assert result["status"] == DetectionStatus.NO_ROUTE.value
        assert result["selected_interface"] is None
        assert "No active physical network adapter" in result["explanation"]

    def test_empty_interfaces_list(self):
        result = detect_active_network_interface(
            interfaces=[],
            os_routes=[],
            active_kernel_ip=None,
            query_host=False,
        )
        assert result["status"] == DetectionStatus.NO_ROUTE.value
        assert result["selected_interface"] is None


# ── Suite 4: Scapy Interface Matching ─────────────────────────────────────────


class TestScapyInterfaceMatching:
    """Verify reliable matching between OS network identifiers and Scapy device identifiers."""

    def test_match_by_device_id_guid(self, mock_interfaces_catalog):
        target_id = "\\Device\\NPF_{33333333-0000-0000-0000-000000000003}"
        matched = match_scapy_interface(target_id=target_id, interfaces=mock_interfaces_catalog)
        assert matched is not None
        assert matched["name"] == "Wi-Fi"

    def test_match_by_ipv4(self, mock_interfaces_catalog):
        matched = match_scapy_interface(target_ip="10.0.0.150", interfaces=mock_interfaces_catalog)
        assert matched is not None
        assert matched["name"] == "Ethernet"
        assert matched["id"] == "\\Device\\NPF_{44444444-0000-0000-0000-000000000004}"

    def test_match_by_name(self, mock_interfaces_catalog):
        matched = match_scapy_interface(target_name="MediaTek Wi-Fi 6", interfaces=mock_interfaces_catalog)
        assert matched is not None
        assert matched["name"] == "Wi-Fi"

    def test_match_nonexistent_returns_none(self, mock_interfaces_catalog):
        matched = match_scapy_interface(target_id="\\Device\\NPF_{nonexistent}", interfaces=mock_interfaces_catalog)
        assert matched is None


# ── Suite 5: Safeguards: No Auto-Capture & Availability Recheck ───────────────


class TestCaptureSafeguardsAndAvailability:
    """Verify that interface detection does not start capture, and availability is rechecked before capture."""

    def test_interface_detection_does_not_start_capture(self):
        """Interface discovery and detection must NEVER automatically launch capture workers."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        assert mgr.session.state == CaptureState.INACTIVE

        detection = mgr.detect_active_interface()
        assert isinstance(detection, dict)
        assert "status" in detection

        # Session MUST remain INACTIVE after detection
        assert mgr.session.state == CaptureState.INACTIVE
        assert mgr.session.process is None
        assert mgr.session.pid is None

    def test_validate_interface_available_success(self, mock_interfaces_catalog):
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        with patch.object(mgr, "get_available_interfaces", return_value={"status": "success", "interfaces": mock_interfaces_catalog}):
            valid, msg = mgr.validate_interface_available("\\Device\\NPF_{33333333-0000-0000-0000-000000000003}")
            assert valid is True
            assert msg == ""

    def test_validate_interface_available_disappeared(self, mock_interfaces_catalog):
        """When an interface disconnects or disappears, return False with a clear error."""
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        with patch.object(mgr, "get_available_interfaces", return_value={"status": "success", "interfaces": mock_interfaces_catalog}):
            valid, msg = mgr.validate_interface_available("\\Device\\NPF_{DISCONNECTED-INTERFACE}")
            assert valid is False
            assert "no longer available" in msg
            assert "refresh" in msg.lower()

    def test_validate_interface_available_empty_rejected(self):
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        valid, msg = mgr.validate_interface_available("")
        assert valid is False
        assert "No interface specified" in msg

    def test_start_continuous_capture_requires_explicit_interface(self):
        mgr = LiveCaptureManager(project_root=PROJECT_ROOT)
        with pytest.raises(ValueError, match="Explicit interface selection is mandatory"):
            mgr.start_continuous_capture(interface_id="")


# ── Suite 6: Streamlit UI Integration (AppTest) ───────────────────────────────


class TestStreamlitInterfaceDetectionUi:
    """Verify Live Monitoring page displays detection status, preselection, manual override, and refresh."""

    def test_apptest_live_monitoring_shows_detection_elements(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35).run()
        sidebar_radio = at.sidebar.radio[0]
        sidebar_radio.set_value("📡 Live Monitoring (Prototype)").run()
        assert not at.exception

        # Check for Auto-detect active interface button
        button_labels = [b.label for b in at.button]
        assert any("Auto-detect active interface" in lbl for lbl in button_labels)
        assert any("Refresh All" in lbl for lbl in button_labels)

        # Check for Choose another interface expander / section
        expander_labels = [e.label for e in at.expander]
        assert any("Choose another interface" in lbl for lbl in expander_labels)

        # Check for markdown detection headers
        md_text = " ".join(m.value for m in at.markdown)
        assert "1. Select Authorized Interface" in md_text
