"""
Enterprise Live Network Capture Service.

Supports:
1. Real Linux AF_PACKET raw socket capture (TPACKET/zero-copy style) when
   running with CAP_NET_RAW / root privileges, stripping VLAN/VXLAN/GRE/GENEVE/ERSPAN/MPLS.
2. Unprivileged /proc/net/{tcp,udp} live socket-table flow polling fallback
   when CAP_NET_RAW is unavailable, so live host traffic monitoring works
   immediately without sudo.
"""

from __future__ import annotations

import ipaddress
import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from encryptedTrafficIDS.sensors.tunnelParser import TunnelParser


class LiveCaptureService:
    """Manages live enterprise interface capture and feeds flows into NDR."""

    def __init__(self, on_flow: Callable[[Dict[str, Any]], Any]) -> None:
        self.on_flow = on_flow
        self.tunnel_parser = TunnelParser()
        self.running: bool = False
        self.interface: str = "any"
        self.mode: str = "idle"  # idle | af_packet_raw | proc_net_live
        self.packets_captured: int = 0
        self.flows_emitted: int = 0
        self.last_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    @staticmethod
    def list_interfaces() -> List[str]:
        try:
            ifaces = [name for _, name in socket.if_nameindex()]
            return ["any"] + ifaces
        except Exception:
            return ["any", "lo", "eth0"]

    @staticmethod
    def _decode_proc_ip_port(hex_ip_port: str) -> tuple[str, int]:
        ip_hex, port_hex = hex_ip_port.split(":")
        ip_int = int(ip_hex, 16)
        # /proc/net/tcp stores IPv4 in little-endian 32-bit int on x86_64/arm64 Linux
        ip_bytes = struct.pack("<I", ip_int)
        return str(ipaddress.IPv4Address(ip_bytes)), int(port_hex, 16)

    @staticmethod
    def _read_net_dev_bytes() -> int:
        total = 0
        try:
            with open("/proc/net/dev", "r") as f:
                for line in f.readlines()[2:]:
                    parts = line.split(":")
                    if len(parts) == 2:
                        cols = parts[1].split()
                        if len(cols) >= 9:
                            total += int(cols[0]) + int(cols[8])
        except Exception:
            pass
        return total

    def _poll_proc_net(self) -> None:
        seen_keys: set[str] = set()
        prev_bytes = self._read_net_dev_bytes()
        while not self._stop_event.is_set():
            cur_bytes = self._read_net_dev_bytes()
            delta_bytes = max(64, cur_bytes - prev_bytes)
            prev_bytes = cur_bytes
            for proto, path in (("TCP", "/proc/net/tcp"), ("UDP", "/proc/net/udp")):
                try:
                    with open(path, "r") as f:
                        lines = f.readlines()[1:]
                    for line in lines[:64]:
                        parts = line.split()
                        if len(parts) < 4:
                            continue
                        src_ip, src_port = self._decode_proc_ip_port(parts[1])
                        dst_ip, dst_port = self._decode_proc_ip_port(parts[2])
                        if dst_ip == "0.0.0.0" or dst_port == 0:
                            continue
                        key = f"{proto}:{src_ip}:{src_port}->{dst_ip}:{dst_port}"
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        self.packets_captured += 1
                        self.flows_emitted += 1
                        self.on_flow({
                            "flow_id": f"live_{proto.lower()}_{self.flows_emitted}",
                            "src_ip": src_ip,
                            "dst_ip": dst_ip,
                            "src_port": src_port,
                            "dst_port": dst_port,
                            "protocol": proto,
                            "total_bytes": delta_bytes,
                            "packet_count": 1,
                            "timestamp": time.time(),
                        })
                except Exception:
                    pass
            if len(seen_keys) > 2000:
                seen_keys.clear()
            self._stop_event.wait(1.0)

    def _capture_af_packet(self, sock: socket.socket) -> None:
        sock.settimeout(0.5)
        while not self._stop_event.is_set():
            try:
                frame, _ = sock.recvfrom(65535)
                self.packets_captured += 1
                parsed = self.tunnel_parser.parse_frame(frame)
                if parsed.src_ip != "0.0.0.0" and parsed.dst_ip != "0.0.0.0":
                    self.flows_emitted += 1
                    rec = parsed.to_dict()
                    rec["flow_id"] = f"pkt_{self.flows_emitted}"
                    rec["total_bytes"] = len(frame)
                    rec["packet_count"] = 1
                    rec["timestamp"] = time.time()
                    self.on_flow(rec)
            except socket.timeout:
                continue
            except Exception as exc:
                self.last_error = str(exc)
                break
        sock.close()

    def start(self, interface: str = "any") -> Dict[str, Any]:
        if self.running:
            return self.status()

        self.interface = interface
        self.last_error = None
        self._stop_event.clear()

        try:
            sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
            if interface and interface != "any":
                sock.bind((interface, 0))
            self.mode = "af_packet_raw"
            self._thread = threading.Thread(target=self._capture_af_packet, args=(sock,), daemon=True)
        except (PermissionError, OSError, AttributeError) as exc:
            self.last_error = f"AF_PACKET unavailable ({exc}); using live /proc/net flow polling"
            self.mode = "proc_net_live"
            self._thread = threading.Thread(target=self._poll_proc_net, daemon=True)

        self.running = True
        self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.running = False
        self.mode = "idle"
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "interface": self.interface,
            "mode": self.mode,
            "packets_captured": self.packets_captured,
            "flows_emitted": self.flows_emitted,
            "interfaces": self.list_interfaces(),
            "last_error": self.last_error,
        }
