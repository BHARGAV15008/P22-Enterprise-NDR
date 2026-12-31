"""
Enterprise Tunnel Decapsulation & Inner-Flow Parser.

Strips and inspects inner flows inside:
- 802.1Q VLAN & 802.1ad QinQ
- VXLAN (UDP 4789)
- GRE (IP proto 47)
- GENEVE (UDP 6081)
- ERSPAN (GRE 0x88BE)
- MPLS (EtherType 0x8847)
"""

from __future__ import annotations

import ipaddress
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DecapsulatedFlow:
    """Normalized inner flow with outer tunnel/VLAN metadata."""

    outer_tunnels: List[str] = field(default_factory=list)
    vlan_ids: List[int] = field(default_factory=list)
    vni: Optional[int] = None
    mpls_labels: List[int] = field(default_factory=list)
    src_ip: str = "0.0.0.0"
    dst_ip: str = "0.0.0.0"
    src_port: int = 0
    dst_port: int = 0
    protocol: str = "TCP"
    payload_offset: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "outer_tunnels": self.outer_tunnels,
            "vlan_ids": self.vlan_ids,
            "vni": self.vni,
            "mpls_labels": self.mpls_labels,
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "src_port": self.src_port,
            "dst_port": self.dst_port,
            "protocol": self.protocol,
            "payload_offset": self.payload_offset,
        }


class TunnelParser:
    """Decapsulates Ethernet/VLAN/QinQ/MPLS/VXLAN/GRE/GENEVE/ERSPAN frames."""

    ETHERTYPE_IPV4 = 0x0800
    ETHERTYPE_VLAN = 0x8100
    ETHERTYPE_QINQ = 0x88A8
    ETHERTYPE_MPLS = 0x8847

    PROTO_TCP = 6
    PROTO_UDP = 17
    PROTO_GRE = 47

    def parse_frame(self, frame: bytes) -> DecapsulatedFlow:
        """Parse raw L2 Ethernet frame, stripping all supported tunnels to inner L3/L4."""
        result = DecapsulatedFlow()
        if len(frame) < 14:
            return result

        offset = 12
        ethertype = struct.unpack("!H", frame[offset : offset + 2])[0]
        offset += 2

        # Strip 802.1Q / 802.1ad QinQ tags
        while ethertype in (self.ETHERTYPE_VLAN, self.ETHERTYPE_QINQ) and offset + 4 <= len(frame):
            tci, next_type = struct.unpack("!HH", frame[offset : offset + 4])
            vlan_id = tci & 0x0FFF
            result.vlan_ids.append(vlan_id)
            result.outer_tunnels.append("QinQ" if ethertype == self.ETHERTYPE_QINQ else "802.1Q")
            ethertype = next_type
            offset += 4

        # Strip MPLS label stack
        if ethertype == self.ETHERTYPE_MPLS:
            result.outer_tunnels.append("MPLS")
            while offset + 4 <= len(frame):
                (label_word,) = struct.unpack("!I", frame[offset : offset + 4])
                result.mpls_labels.append((label_word >> 12) & 0xFFFFF)
                bos = (label_word >> 8) & 0x1
                offset += 4
                if bos == 1:
                    ethertype = self.ETHERTYPE_IPV4
                    break

        if ethertype == self.ETHERTYPE_IPV4 and offset + 20 <= len(frame):
            offset = self._parse_ipv4_and_tunnels(frame, offset, result)

        result.payload_offset = offset
        return result

    def _parse_ipv4_and_tunnels(self, frame: bytes, offset: int, res: DecapsulatedFlow, depth: int = 0) -> int:
        if depth > 3 or offset + 20 > len(frame):
            return offset

        ver_ihl = frame[offset]
        ihl = (ver_ihl & 0x0F) * 4
        proto = frame[offset + 9]
        src_ip = str(ipaddress.IPv4Address(frame[offset + 12 : offset + 16]))
        dst_ip = str(ipaddress.IPv4Address(frame[offset + 16 : offset + 20]))
        l4_offset = offset + ihl

        # GRE / ERSPAN
        if proto == self.PROTO_GRE and l4_offset + 4 <= len(frame):
            flags_ver, gre_proto = struct.unpack("!HH", frame[l4_offset : l4_offset + 4])
            gre_len = 4 + (4 if (flags_ver & 0x2000) else 0) + (4 if (flags_ver & 0x1000) else 0)
            if gre_proto == 0x88BE:  # ERSPAN Type II
                res.outer_tunnels.append("ERSPAN")
                inner_eth = l4_offset + gre_len + 8
                if inner_eth + 14 <= len(frame):
                    return self._strip_inner_eth(frame, inner_eth, res, depth + 1)
            else:
                res.outer_tunnels.append("GRE")
                if gre_proto == self.ETHERTYPE_IPV4:
                    return self._parse_ipv4_and_tunnels(frame, l4_offset + gre_len, res, depth + 1)

        # UDP -> check VXLAN (4789) or GENEVE (6081)
        if proto == self.PROTO_UDP and l4_offset + 8 <= len(frame):
            sport, dport = struct.unpack("!HH", frame[l4_offset : l4_offset + 4])
            if dport == 4789 and l4_offset + 16 <= len(frame):
                res.outer_tunnels.append("VXLAN")
                vni_bytes = frame[l4_offset + 12 : l4_offset + 15]
                res.vni = int.from_bytes(vni_bytes, "big")
                return self._strip_inner_eth(frame, l4_offset + 16, res, depth + 1)
            if dport == 6081 and l4_offset + 16 <= len(frame):
                res.outer_tunnels.append("GENEVE")
                opt_len = (frame[l4_offset + 8] & 0x3F) * 4
                vni_bytes = frame[l4_offset + 12 : l4_offset + 15]
                res.vni = int.from_bytes(vni_bytes, "big")
                return self._strip_inner_eth(frame, l4_offset + 16 + opt_len, res, depth + 1)
            res.src_ip, res.dst_ip, res.src_port, res.dst_port, res.protocol = src_ip, dst_ip, sport, dport, "UDP"
            return l4_offset + 8

        if proto == self.PROTO_TCP and l4_offset + 4 <= len(frame):
            sport, dport = struct.unpack("!HH", frame[l4_offset : l4_offset + 4])
            res.src_ip, res.dst_ip, res.src_port, res.dst_port, res.protocol = src_ip, dst_ip, sport, dport, "TCP"
            return l4_offset + 20

        res.src_ip, res.dst_ip, res.protocol = src_ip, dst_ip, str(proto)
        return l4_offset

    def _strip_inner_eth(self, frame: bytes, eth_off: int, res: DecapsulatedFlow, depth: int) -> int:
        if eth_off + 14 > len(frame):
            return eth_off
        off = eth_off + 12
        etype = struct.unpack("!H", frame[off : off + 2])[0]
        off += 2
        while etype in (self.ETHERTYPE_VLAN, self.ETHERTYPE_QINQ) and off + 4 <= len(frame):
            tci, etype = struct.unpack("!HH", frame[off : off + 4])
            res.vlan_ids.append(tci & 0x0FFF)
            off += 4
        if etype == self.ETHERTYPE_IPV4:
            return self._parse_ipv4_and_tunnels(frame, off, res, depth)
        return off
