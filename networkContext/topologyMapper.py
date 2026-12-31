"""
Dynamic Network Topology & Asset CMDB Enricher.

Integrates BGP/OSPF route awareness, passive DHCP/DNS lease tracking,
Active Directory / LDAP user-to-IP mapping, and Cloud Metadata sync
(AWS VPC / Azure NSG / GCP VPC) so alerts display User + Hostname + VLAN + Cloud VPC.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EnrichedNetworkContext:
    ip: str
    hostname: Optional[str] = None
    ad_user: Optional[str] = None
    vlan_id: Optional[int] = None
    asn: Optional[int] = None
    bgp_prefix: Optional[str] = None
    ospf_area: Optional[str] = None
    cloud_provider: Optional[str] = None  # aws | azure | gcp
    cloud_vpc: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ip": self.ip,
            "hostname": self.hostname,
            "ad_user": self.ad_user,
            "vlan_id": self.vlan_id,
            "asn": self.asn,
            "bgp_prefix": self.bgp_prefix,
            "ospf_area": self.ospf_area,
            "cloud_provider": self.cloud_provider,
            "cloud_vpc": self.cloud_vpc,
        }


class NetworkTopologyMapper:
    """Enriches raw IPs with AD/LDAP, DHCP/DNS, BGP/OSPF, VLAN, and Cloud VPC metadata."""

    def __init__(self) -> None:
        self._dhcp_dns: Dict[str, str] = {}
        self._ad_users: Dict[str, str] = {}
        self._vlans: Dict[str, int] = {}
        self._bgp_routes: List[tuple[ipaddress._BaseNetwork, int]] = []
        self._ospf_areas: List[tuple[ipaddress._BaseNetwork, str]] = []
        self._cloud_vpcs: List[tuple[ipaddress._BaseNetwork, str, str]] = []

    def register_dhcp_dns_lease(self, ip: str, hostname: str) -> None:
        self._dhcp_dns[ip] = hostname

    def register_ad_user_session(self, ip: str, username: str) -> None:
        self._ad_users[ip] = username

    def register_vlan_binding(self, ip: str, vlan_id: int) -> None:
        self._vlans[ip] = int(vlan_id)

    def register_bgp_route(self, cidr: str, asn: int) -> None:
        self._bgp_routes.append((ipaddress.ip_network(cidr, strict=False), int(asn)))

    def register_ospf_area(self, cidr: str, area: str) -> None:
        self._ospf_areas.append((ipaddress.ip_network(cidr, strict=False), area))

    def sync_cloud_vpc(self, cidr: str, provider: str, vpc_id: str) -> None:
        self._cloud_vpcs.append((ipaddress.ip_network(cidr, strict=False), provider, vpc_id))

    def resolve(self, ip_str: str, vlan_hint: Optional[int] = None) -> EnrichedNetworkContext:
        ctx = EnrichedNetworkContext(
            ip=ip_str,
            hostname=self._dhcp_dns.get(ip_str),
            ad_user=self._ad_users.get(ip_str),
            vlan_id=vlan_hint if vlan_hint is not None else self._vlans.get(ip_str),
        )
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            for net, asn in self._bgp_routes:
                if ip_obj in net:
                    ctx.asn = asn
                    ctx.bgp_prefix = str(net)
                    break
            for net, area in self._ospf_areas:
                if ip_obj in net:
                    ctx.ospf_area = area
                    break
            for net, prov, vpc_id in self._cloud_vpcs:
                if ip_obj in net:
                    ctx.cloud_provider = prov
                    ctx.cloud_vpc = vpc_id
                    break
        except ValueError:
            pass
        return ctx
