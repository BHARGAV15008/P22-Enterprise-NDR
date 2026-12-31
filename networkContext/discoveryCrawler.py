"""
Automated L2/L3 Topology Discovery Crawler (LLDP/CDP/ARP/BGP/OSPF).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class NetworkDeviceNode:
    device_id: str
    ip: str
    device_type: str  # core_router | distribution_switch | access_switch | server | endpoint
    status: str = "up"  # up | down
    parent_id: Optional[str] = None
    neighbors: Set[str] = field(default_factory=set)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "ip": self.ip,
            "device_type": self.device_type,
            "status": self.status,
            "parent_id": self.parent_id,
            "neighbors": sorted(self.neighbors),
        }


class TopologyDiscoveryCrawler:
    """Builds parent-child L2/L3 dependency graph from LLDP/CDP/BGP/OSPF neighbors."""

    def __init__(self) -> None:
        self.devices: Dict[str, NetworkDeviceNode] = {}
        self.links: List[Dict[str, str]] = []

    def register_device(
        self,
        device_id: str,
        ip: str,
        device_type: str,
        parent_id: Optional[str] = None,
        status: str = "up",
    ) -> NetworkDeviceNode:
        node = NetworkDeviceNode(
            device_id=device_id,
            ip=ip,
            device_type=device_type,
            status=status,
            parent_id=parent_id,
        )
        self.devices[device_id] = node
        if parent_id and parent_id in self.devices:
            self.devices[parent_id].neighbors.add(device_id)
            node.neighbors.add(parent_id)
            self.links.append({"parent": parent_id, "child": device_id, "protocol": "LLDP/CDP"})
        return node

    def ingest_lldp_neighbor(self, local_id: str, remote_id: str, protocol: str = "LLDP") -> None:
        if local_id in self.devices and remote_id in self.devices:
            self.devices[local_id].neighbors.add(remote_id)
            self.devices[remote_id].neighbors.add(local_id)
            if self.devices[remote_id].parent_id is None:
                self.devices[remote_id].parent_id = local_id
            self.links.append({"parent": local_id, "child": remote_id, "protocol": protocol})

    def get_upstream_ancestors(self, device_id: str) -> List[str]:
        ancestors: List[str] = []
        seen: Set[str] = set()
        curr = self.devices.get(device_id)
        while curr and curr.parent_id and curr.parent_id not in seen:
            seen.add(curr.parent_id)
            ancestors.append(curr.parent_id)
            curr = self.devices.get(curr.parent_id)
        return ancestors

    def export_graph(self) -> Dict[str, Any]:
        return {
            "devices": [d.to_dict() for d in self.devices.values()],
            "links": self.links,
        }
