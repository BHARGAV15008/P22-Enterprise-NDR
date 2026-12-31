"""
sFlow v5 Binary Parser, ICMP Availability Probe, and Syslog Collector.
"""

from __future__ import annotations

import ipaddress
import re
import struct
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional


class SFlowV5Parser:
    """Decodes sFlow v5 XDR datagrams (RFC 3176)."""

    def parse_datagram(self, payload: bytes) -> Dict[str, Any]:
        if len(payload) < 28:
            raise ValueError("Datagram too short for sFlow v5 header")
        version, addr_type = struct.unpack("!II", payload[:8])
        if version != 5:
            raise ValueError(f"Expected sFlow version 5, got {version}")
        if addr_type != 1:  # IPv4
            raise ValueError(f"Unsupported sFlow agent address type: {addr_type}")

        agent_ip = str(ipaddress.IPv4Address(payload[8:12]))
        sub_agent_id, seq_num, uptime_ms, num_samples = struct.unpack("!IIII", payload[12:28])
        return {
            "version": version,
            "agent_ip": agent_ip,
            "sub_agent_id": sub_agent_id,
            "sequence_number": seq_num,
            "uptime_ms": uptime_ms,
            "num_samples": num_samples,
            "timestamp": time.time(),
        }


class ICMPProbe:
    """Lightweight ICMP/TCP availability & RTT latency tracker."""

    def __init__(self, timeout_ms: float = 1000.0) -> None:
        self.timeout_ms = timeout_ms
        self.results: Dict[str, Dict[str, Any]] = {}

    def record_probe(self, target_ip: str, reachable: bool, rtt_ms: float) -> Dict[str, Any]:
        entry = {
            "target_ip": target_ip,
            "reachable": reachable,
            "rtt_ms": round(rtt_ms, 3),
            "packet_loss_pct": 0.0 if reachable else 100.0,
            "checked_at": time.time(),
        }
        self.results[target_ip] = entry
        return entry


class SyslogReceiver:
    """Parses RFC 3164 / RFC 5424 Syslog messages into structured events."""

    PRI_RE = re.compile(r"^<(\d{1,3})>(.*)$")

    def __init__(self, max_buffer: int = 5000) -> None:
        self.buffer: Deque[Dict[str, Any]] = deque(maxlen=max_buffer)

    def ingest_message(self, raw_msg: str, source_ip: str = "0.0.0.0") -> Dict[str, Any]:
        pri = 13
        body = raw_msg.strip()
        m = self.PRI_RE.match(body)
        if m:
            pri = int(m.group(1))
            body = m.group(2).strip()
        facility = pri >> 3
        severity = pri & 0x07
        event = {
            "source_ip": source_ip,
            "facility": facility,
            "severity": severity,
            "message": body,
            "timestamp": time.time(),
        }
        self.buffer.append(event)
        return event
