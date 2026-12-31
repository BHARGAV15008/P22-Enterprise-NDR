"""
Micro-Segmentation & Cross-Zone Policy Engine for P22 Enterprise NDR.

Loads Network Zones (PCI-DSS, Production-DB, Corp-WiFi, Guest, IoT/OT)
from `configs/networkZones.yaml` and flags unauthorized East-West
cross-zone encrypted flows immediately before ML anomaly thresholds trigger.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from encryptedTrafficIDS.utils.configLoader import ConfigLoader


@dataclass
class NetworkZone:
    name: str
    cidrs: List[str] = field(default_factory=list)
    vlans: List[int] = field(default_factory=list)
    trust_level: int = 50
    _nets: List[ipaddress._BaseNetwork] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._nets = [ipaddress.ip_network(c, strict=False) for c in self.cidrs]

    def matches(self, ip_str: str, vlan_id: Optional[int] = None) -> bool:
        if vlan_id is not None and int(vlan_id) in self.vlans:
            return True
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            return any(ip_obj in net for net in self._nets)
        except ValueError:
            return False


@dataclass
class ZoneViolation:
    policy_name: str
    src_ip: str
    dst_ip: str
    src_zone: str
    dst_zone: str
    action: str
    severity: str
    compliance: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "src_zone": self.src_zone,
            "dst_zone": self.dst_zone,
            "action": self.action,
            "severity": self.severity,
            "compliance": self.compliance,
        }


class NetworkPolicyEngine:
    """Evaluates East-West flows against micro-segmentation zone rules."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        if config is None:
            try:
                config = ConfigLoader().loadConfig("networkZones")
            except Exception:
                config = {}
        self.zones: Dict[str, NetworkZone] = {}
        for z_name, z_cfg in (config.get("zones") or {}).items():
            self.zones[z_name] = NetworkZone(
                name=z_name,
                cidrs=list(z_cfg.get("cidrs", [])),
                vlans=[int(v) for v in z_cfg.get("vlans", [])],
                trust_level=int(z_cfg.get("trustLevel", 50)),
            )
        self.policies: List[Dict[str, Any]] = list(config.get("crossZonePolicies") or [])

    def resolve_zone(self, ip_str: str, vlan_id: Optional[int] = None) -> str:
        for z_name, zone in self.zones.items():
            if zone.matches(ip_str, vlan_id):
                return z_name
        return "External"

    def evaluate_flow(
        self,
        src_ip: str,
        dst_ip: str,
        src_vlan: Optional[int] = None,
        dst_vlan: Optional[int] = None,
    ) -> Optional[ZoneViolation]:
        src_zone = self.resolve_zone(src_ip, src_vlan)
        dst_zone = self.resolve_zone(dst_ip, dst_vlan)
        for pol in self.policies:
            if pol.get("srcZone") == src_zone and pol.get("dstZone") == dst_zone:
                return ZoneViolation(
                    policy_name=str(pol.get("name", "ZoneViolation")),
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_zone=src_zone,
                    dst_zone=dst_zone,
                    action=str(pol.get("action", "alert")),
                    severity=str(pol.get("severity", "high")),
                    compliance=list(pol.get("compliance", [])),
                )
        return None
