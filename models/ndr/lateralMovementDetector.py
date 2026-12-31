"""
Asset Discovery, Topology Graph, and East-West Lateral Movement Detector.
"""

from __future__ import annotations

import ipaddress
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


LATERAL_MOVEMENT_PORTS = {
    22: "SSH",
    135: "MS-RPC",
    139: "NetBIOS",
    445: "SMB",
    389: "LDAP",
    636: "LDAPS",
    88: "Kerberos",
    3389: "RDP",
    5985: "WinRM-HTTP",
    5986: "WinRM-HTTPS",
}


def is_internal_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


@dataclass
class AssetNode:
    ip: str
    is_internal: bool
    role: str = "workstation"  # workstation | server | domain_controller | external
    total_bytes_sent: int = 0
    total_bytes_recv: int = 0
    flow_count: int = 0
    open_service_ports: Set[int] = field(default_factory=set)
    risk_score: float = 0.0
    last_seen: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.ip,
            "ip": self.ip,
            "is_internal": self.is_internal,
            "role": self.role,
            "total_bytes_sent": self.total_bytes_sent,
            "total_bytes_recv": self.total_bytes_recv,
            "flow_count": self.flow_count,
            "open_service_ports": sorted(self.open_service_ports),
            "risk_score": round(self.risk_score, 4),
            "last_seen": self.last_seen,
        }


@dataclass
class TopologyEdge:
    src_ip: str
    dst_ip: str
    protocols: Set[str] = field(default_factory=set)
    dst_ports: Set[int] = field(default_factory=set)
    flow_count: int = 0
    total_bytes: int = 0
    is_east_west: bool = False
    risk_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.src_ip,
            "target": self.dst_ip,
            "protocols": sorted(self.protocols),
            "dst_ports": sorted(self.dst_ports),
            "flow_count": self.flow_count,
            "total_bytes": self.total_bytes,
            "is_east_west": self.is_east_west,
            "risk_score": round(self.risk_score, 4),
        }


@dataclass
class LateralMovementAlert:
    src_ip: str
    dst_ip: str
    dst_port: int
    service: str
    indicator: str
    severity: str
    risk_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "dst_port": self.dst_port,
            "service": self.service,
            "indicator": self.indicator,
            "severity": self.severity,
            "risk_score": round(self.risk_score, 4),
        }


class LateralMovementDetector:
    """Tracks discovered assets, topology graph, and East-West lateral movement."""

    def __init__(self, fanout_threshold: int = 4):
        self.fanout_threshold = fanout_threshold
        self.nodes: Dict[str, AssetNode] = {}
        self.edges: Dict[Tuple[str, str], TopologyEdge] = {}
        self.internal_peers_by_src: Dict[str, Set[str]] = defaultdict(set)
        self.internal_ports_by_pair: Dict[Tuple[str, str], Set[int]] = defaultdict(set)

    def _get_or_create_node(self, ip: str) -> AssetNode:
        if ip not in self.nodes:
            internal = is_internal_ip(ip)
            self.nodes[ip] = AssetNode(
                ip=ip,
                is_internal=internal,
                role="workstation" if internal else "external",
            )
        return self.nodes[ip]

    def observe_flow(
        self,
        src_ip: str,
        dst_ip: str,
        dst_port: int,
        protocol: str,
        total_bytes: int,
        threat_score: float = 0.0,
    ) -> List[LateralMovementAlert]:
        now = time.time()
        src_node = self._get_or_create_node(src_ip)
        dst_node = self._get_or_create_node(dst_ip)

        src_node.total_bytes_sent += int(total_bytes)
        src_node.flow_count += 1
        src_node.last_seen = now
        src_node.risk_score = max(src_node.risk_score, threat_score)

        dst_node.total_bytes_recv += int(total_bytes)
        dst_node.flow_count += 1
        dst_node.last_seen = now
        dst_node.open_service_ports.add(int(dst_port))
        if dst_node.is_internal:
            if 88 in dst_node.open_service_ports or 389 in dst_node.open_service_ports:
                dst_node.role = "domain_controller"
            elif dst_port in (80, 443, 445, 3389, 22, 5432, 3306):
                dst_node.role = "server"

        east_west = src_node.is_internal and dst_node.is_internal and src_ip != dst_ip
        edge_key = (src_ip, dst_ip)
        if edge_key not in self.edges:
            self.edges[edge_key] = TopologyEdge(src_ip=src_ip, dst_ip=dst_ip, is_east_west=east_west)
        edge = self.edges[edge_key]
        edge.protocols.add(str(protocol).upper())
        edge.dst_ports.add(int(dst_port))
        edge.flow_count += 1
        edge.total_bytes += int(total_bytes)
        edge.risk_score = max(edge.risk_score, threat_score)

        alerts: List[LateralMovementAlert] = []
        if east_west:
            self.internal_peers_by_src[src_ip].add(dst_ip)
            self.internal_ports_by_pair[edge_key].add(int(dst_port))

            if dst_port in LATERAL_MOVEMENT_PORTS:
                svc = LATERAL_MOVEMENT_PORTS[dst_port]
                # Fan-out across multiple internal hosts on admin/remote-exec ports
                if len(self.internal_peers_by_src[src_ip]) >= self.fanout_threshold:
                    alerts.append(
                        LateralMovementAlert(
                            src_ip=src_ip,
                            dst_ip=dst_ip,
                            dst_port=dst_port,
                            service=svc,
                            indicator=f"east_west_admin_fanout({len(self.internal_peers_by_src[src_ip])}_hosts)",
                            severity="high",
                            risk_score=0.82,
                        )
                    )
                elif dst_port in (445, 3389, 5985, 5986, 135):
                    alerts.append(
                        LateralMovementAlert(
                            src_ip=src_ip,
                            dst_ip=dst_ip,
                            dst_port=dst_port,
                            service=svc,
                            indicator=f"east_west_remote_service:{svc}",
                            severity="medium",
                            risk_score=0.60,
                        )
                    )

            # Internal port scan detection
            if len(self.internal_ports_by_pair[edge_key]) >= 10:
                alerts.append(
                    LateralMovementAlert(
                        src_ip=src_ip,
                        dst_ip=dst_ip,
                        dst_port=dst_port,
                        service="SCAN",
                        indicator=f"internal_port_scan({len(self.internal_ports_by_pair[edge_key])}_ports)",
                        severity="high",
                        risk_score=0.80,
                    )
                )

        # DNS tunneling heuristic (large UDP/53 flow)
        if int(dst_port) == 53 and total_bytes > 4096:
            alerts.append(
                LateralMovementAlert(
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    dst_port=53,
                    service="DNS",
                    indicator="high_volume_dns_tunneling_suspect",
                    severity="medium",
                    risk_score=0.68,
                )
            )

        for a in alerts:
            src_node.risk_score = max(src_node.risk_score, a.risk_score)
            edge.risk_score = max(edge.risk_score, a.risk_score)

        return alerts

    def get_topology_graph(self) -> Dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges.values()],
            "stats": {
                "total_assets": len(self.nodes),
                "internal_assets": sum(1 for n in self.nodes.values() if n.is_internal),
                "external_assets": sum(1 for n in self.nodes.values() if not n.is_internal),
                "east_west_edges": sum(1 for e in self.edges.values() if e.is_east_west),
            },
        }
