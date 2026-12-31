"""
Entity & Asset Profiler for P22 Enterprise NDR.

Automatically discovers internal assets (IPs, MACs, Hostnames, Roles:
Server / Workstation / IoT / Domain Controller) and classifies traffic
into North-South vs East-West (Lateral Movement).
"""

from __future__ import annotations

import ipaddress
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set


class TrafficDirection(str, Enum):
    EAST_WEST = "east_west"
    NORTH_SOUTH_OUTBOUND = "north_south_outbound"
    NORTH_SOUTH_INBOUND = "north_south_inbound"
    EXTERNAL_ONLY = "external_only"


SERVER_PORTS = {22, 25, 53, 80, 443, 445, 3306, 3389, 5432, 6379, 8080, 8443, 9092}
DC_PORTS = {88, 389, 636, 3268}
IOT_PORTS = {1883, 8883, 5683, 502, 554}


@dataclass
class AssetRecord:
    """Discovered network asset profile."""

    ip: str
    subnet: str
    is_internal: bool
    mac: Optional[str] = None
    hostname: Optional[str] = None
    role: str = "workstation"  # workstation | server | iot | domain_controller | external
    os_hint: Optional[str] = None
    observed_ports: Set[int] = field(default_factory=set)
    observed_ja4: Set[str] = field(default_factory=set)
    bytes_sent: int = 0
    bytes_received: int = 0
    flow_count: int = 0
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ip": self.ip,
            "subnet": self.subnet,
            "is_internal": self.is_internal,
            "mac": self.mac,
            "hostname": self.hostname,
            "role": self.role,
            "os_hint": self.os_hint,
            "observed_ports": sorted(self.observed_ports),
            "observed_ja4_count": len(self.observed_ja4),
            "bytes_sent": self.bytes_sent,
            "bytes_received": self.bytes_received,
            "flow_count": self.flow_count,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
        }


class EntityProfiler:
    """Discovers and profiles network assets and traffic directionality."""

    def __init__(self, internal_cidrs: Optional[List[str]] = None) -> None:
        cidrs = internal_cidrs or ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
        self._internal_nets = [ipaddress.ip_network(c, strict=False) for c in cidrs]
        self.assets: Dict[str, AssetRecord] = {}

    def is_internal_ip(self, ip_str: str) -> bool:
        try:
            ip = ipaddress.ip_address(ip_str)
            return ip.is_loopback or ip.is_link_local or any(ip in net for net in self._internal_nets)
        except ValueError:
            return False

    @staticmethod
    def _subnet_of(ip_str: str) -> str:
        try:
            ip = ipaddress.ip_address(ip_str)
            if ip.version == 4:
                return str(ipaddress.ip_network(f"{ip_str}/24", strict=False))
            return str(ipaddress.ip_network(f"{ip_str}/64", strict=False))
        except ValueError:
            return "unknown"

    def _get_or_create(self, ip: str, mac: Optional[str] = None, hostname: Optional[str] = None) -> AssetRecord:
        if ip not in self.assets:
            internal = self.is_internal_ip(ip)
            self.assets[ip] = AssetRecord(
                ip=ip,
                subnet=self._subnet_of(ip),
                is_internal=internal,
                mac=mac,
                hostname=hostname,
                role="workstation" if internal else "external",
            )
        rec = self.assets[ip]
        if mac and not rec.mac:
            rec.mac = mac
        if hostname and not rec.hostname:
            rec.hostname = hostname
        return rec

    @staticmethod
    def _infer_role(rec: AssetRecord, hostname: Optional[str]) -> str:
        if not rec.is_internal:
            return "external"
        if rec.observed_ports & DC_PORTS:
            return "domain_controller"
        if rec.observed_ports & IOT_PORTS or (hostname and any(k in hostname.lower() for k in ("cam", "iot", "sensor", "printer"))):
            return "iot"
        if (rec.observed_ports & SERVER_PORTS) or (hostname and any(k in hostname.lower() for k in ("srv", "api", "db", "web", "dc"))):
            return "server"
        return rec.role

    def profile_flow(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        """Update asset profiles for src/dst and classify North-South vs East-West."""
        src_ip = str(flow.get("src_ip", "0.0.0.0"))
        dst_ip = str(flow.get("dst_ip", "0.0.0.0"))
        dst_port = int(flow.get("dst_port", 0) or 0)
        total_bytes = int(flow.get("total_bytes", 0) or 0)
        now = float(flow.get("timestamp") or time.time())

        src_rec = self._get_or_create(src_ip, mac=flow.get("src_mac"), hostname=flow.get("src_hostname"))
        dst_rec = self._get_or_create(dst_ip, mac=flow.get("dst_mac"), hostname=flow.get("dst_hostname"))

        src_rec.bytes_sent += total_bytes
        src_rec.flow_count += 1
        src_rec.last_seen = now
        if flow.get("ja4"):
            src_rec.observed_ja4.add(str(flow["ja4"]))

        dst_rec.bytes_received += total_bytes
        dst_rec.flow_count += 1
        dst_rec.last_seen = now
        if dst_port > 0:
            dst_rec.observed_ports.add(dst_port)

        src_rec.role = self._infer_role(src_rec, flow.get("src_hostname"))
        dst_rec.role = self._infer_role(dst_rec, flow.get("dst_hostname"))

        if src_rec.is_internal and dst_rec.is_internal:
            direction = TrafficDirection.EAST_WEST
        elif src_rec.is_internal and not dst_rec.is_internal:
            direction = TrafficDirection.NORTH_SOUTH_OUTBOUND
        elif not src_rec.is_internal and dst_rec.is_internal:
            direction = TrafficDirection.NORTH_SOUTH_INBOUND
        else:
            direction = TrafficDirection.EXTERNAL_ONLY

        return {
            "direction": direction.value,
            "is_east_west": direction == TrafficDirection.EAST_WEST,
            "src_role": src_rec.role,
            "dst_role": dst_rec.role,
            "src_subnet": src_rec.subnet,
            "dst_subnet": dst_rec.subnet,
        }

    def list_assets(self, internal_only: bool = False) -> List[Dict[str, Any]]:
        records = [a for a in self.assets.values() if not internal_only or a.is_internal]
        records.sort(key=lambda a: a.flow_count, reverse=True)
        return [r.to_dict() for r in records]
