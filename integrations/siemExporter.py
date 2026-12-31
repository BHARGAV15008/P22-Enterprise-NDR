"""
SIEM / Syslog CEF Exporter for Splunk, Wazuh, and IBM QRadar.
"""

from __future__ import annotations

import socket
from typing import List, Optional


class SIEMExporter:
    """Formats and exports NDR incidents/alerts as ArcSight CEF over Syslog."""

    def __init__(self, syslog_host: Optional[str] = None, syslog_port: int = 514, max_log: int = 500) -> None:
        self.syslog_host = syslog_host
        self.syslog_port = syslog_port
        self.max_log = max_log
        self.cef_history: List[str] = []

    @staticmethod
    def format_cef(
        signature_id: str,
        name: str,
        severity_0_to_10: int,
        src_ip: str,
        dst_ip: str,
        mitre_ids: Optional[List[str]] = None,
        threat_score: int = 0,
    ) -> str:
        sev = max(1, min(10, int(severity_0_to_10)))
        mitre_str = ",".join(mitre_ids or [])
        ext = f"src={src_ip} dst={dst_ip} cn1Label=ThreatScore cn1={threat_score} cs1Label=MITRE cs1={mitre_str}"
        return f"CEF:0|P22|EnterpriseNDR|2.0|{signature_id}|{name}|{sev}|{ext}"

    def export_cef(
        self,
        signature_id: str,
        name: str,
        src_ip: str,
        dst_ip: str,
        threat_score: int,
        mitre_ids: Optional[List[str]] = None,
        emit_udp: bool = False,
    ) -> str:
        sev = max(1, min(10, int(round(threat_score / 10.0))))
        cef = self.format_cef(signature_id, name, sev, src_ip, dst_ip, mitre_ids, threat_score)
        self.cef_history.append(cef)
        if len(self.cef_history) > self.max_log:
            self.cef_history = self.cef_history[-self.max_log :]

        if emit_udp and self.syslog_host:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.sendto(cef.encode("utf-8"), (self.syslog_host, self.syslog_port))
                sock.close()
            except OSError:
                pass
        return cef
