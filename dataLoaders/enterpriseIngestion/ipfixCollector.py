"""
NetFlow v5/v9 & IPFIX Telemetry Collector for P22 Enterprise NDR.

Ingests flow telemetry directly from enterprise routers and switches
(Cisco/Juniper/Arista) without full PCAP capture overhead.
"""

from __future__ import annotations

import ipaddress
import socket
import struct
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional


NETFLOW_V5_HEADER_FMT = "!HHIIIIBBH"  # 24 bytes
NETFLOW_V5_RECORD_FMT = "!IIIHHIIIIHHBBBBHHBBH"  # 48 bytes

PROTO_MAP = {1: "ICMP", 6: "TCP", 17: "UDP", 47: "GRE", 50: "ESP"}


@dataclass
class NetFlowRecord:
    """Normalized enterprise flow record from NetFlow v5/v9 or IPFIX."""

    flow_id: str
    version: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    total_bytes: int
    packet_count: int
    duration_sec: float
    tcp_flags: int = 0
    exporter_ip: str = "0.0.0.0"
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flow_id": self.flow_id,
            "version": self.version,
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "src_port": self.src_port,
            "dst_port": self.dst_port,
            "protocol": self.protocol,
            "total_bytes": self.total_bytes,
            "packet_count": self.packet_count,
            "duration_sec": round(self.duration_sec, 4),
            "tcp_flags": self.tcp_flags,
            "exporter_ip": self.exporter_ip,
            "timestamp": self.timestamp,
        }


class IPFIXCollector:
    """Parses NetFlow v5 binary packets and NetFlow v9/IPFIX structured records."""

    def __init__(self, max_buffer_size: int = 10000) -> None:
        self.buffer: Deque[NetFlowRecord] = deque(maxlen=max_buffer_size)
        self.total_received: int = 0

    @staticmethod
    def _int_to_ip(ip_int: int) -> str:
        return str(ipaddress.IPv4Address(ip_int))

    def parse_netflow_v5_packet(self, payload: bytes, exporter_ip: str = "0.0.0.0") -> List[NetFlowRecord]:
        """Decode raw NetFlow v5 UDP datagram into normalized NetFlowRecord objects."""
        header_size = struct.calcsize(NETFLOW_V5_HEADER_FMT)
        rec_size = struct.calcsize(NETFLOW_V5_RECORD_FMT)
        if len(payload) < header_size:
            raise ValueError(f"Packet too short for NetFlow v5 header: {len(payload)} bytes")

        version, count, _sys_uptime, unix_secs, unix_nsecs, flow_seq, _eng_type, _eng_id, _sampling = struct.unpack(
            NETFLOW_V5_HEADER_FMT, payload[:header_size]
        )
        if version != 5:
            raise ValueError(f"Expected NetFlow version 5, got {version}")

        base_ts = float(unix_secs) + float(unix_nsecs) / 1e9
        records: List[NetFlowRecord] = []

        for idx in range(count):
            offset = header_size + idx * rec_size
            if offset + rec_size > len(payload):
                break
            fields = struct.unpack(NETFLOW_V5_RECORD_FMT, payload[offset : offset + rec_size])
            (
                src_addr,
                dst_addr,
                _next_hop,
                _in_if,
                _out_if,
                d_pkts,
                d_octets,
                first_ms,
                last_ms,
                src_port,
                dst_port,
                _pad1,
                tcp_flags,
                prot,
                _tos,
                _src_as,
                _dst_as,
                _src_mask,
                _dst_mask,
                _pad2,
            ) = fields

            duration = max(0.001, (last_ms - first_ms) / 1000.0) if last_ms >= first_ms else 0.001
            rec = NetFlowRecord(
                flow_id=f"nf5_{flow_seq}_{idx}",
                version=5,
                src_ip=self._int_to_ip(src_addr),
                dst_ip=self._int_to_ip(dst_addr),
                src_port=int(src_port),
                dst_port=int(dst_port),
                protocol=PROTO_MAP.get(int(prot), str(prot)),
                total_bytes=int(d_octets),
                packet_count=int(d_pkts),
                duration_sec=duration,
                tcp_flags=int(tcp_flags),
                exporter_ip=exporter_ip,
                timestamp=base_ts or time.time(),
            )
            records.append(rec)
            self.buffer.append(rec)
            self.total_received += 1

        return records

    def ingest_ipfix_record(self, raw: Dict[str, Any], exporter_ip: str = "0.0.0.0") -> NetFlowRecord:
        """Normalize NetFlow v9 / IPFIX RFC 7011 JSON/template record."""
        src_ip = str(raw.get("sourceIPv4Address") or raw.get("IPV4_SRC_ADDR") or raw.get("src_ip") or "0.0.0.0")
        dst_ip = str(raw.get("destinationIPv4Address") or raw.get("IPV4_DST_ADDR") or raw.get("dst_ip") or "0.0.0.0")
        src_port = int(raw.get("sourceTransportPort") or raw.get("L4_SRC_PORT") or raw.get("src_port") or 0)
        dst_port = int(raw.get("destinationTransportPort") or raw.get("L4_DST_PORT") or raw.get("dst_port") or 0)
        proto_raw = raw.get("protocolIdentifier") or raw.get("PROTOCOL") or raw.get("protocol") or 6
        protocol = PROTO_MAP.get(int(proto_raw), str(proto_raw).upper()) if str(proto_raw).isdigit() else str(proto_raw).upper()
        total_bytes = int(raw.get("octetDeltaCount") or raw.get("IN_BYTES") or raw.get("total_bytes") or 0)
        packet_count = int(raw.get("packetDeltaCount") or raw.get("IN_PKTS") or raw.get("packet_count") or 1)
        duration_ms = float(raw.get("flowDurationMilliseconds") or 100.0)

        rec = NetFlowRecord(
            flow_id=str(raw.get("flow_id") or f"ipfix_{int(time.time() * 1000)}_{self.total_received}"),
            version=10,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=protocol,
            total_bytes=total_bytes,
            packet_count=packet_count,
            duration_sec=max(0.001, duration_ms / 1000.0),
            tcp_flags=int(raw.get("tcpControlBits", 0) or 0),
            exporter_ip=exporter_ip,
            timestamp=float(raw.get("timestamp") or time.time()),
        )
        self.buffer.append(rec)
        self.total_received += 1
        return rec

    def drain_records(self, limit: int = 256) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        while self.buffer and len(out) < limit:
            out.append(self.buffer.popleft().to_dict())
        return out
