"""
SIEM & ITSM Connectors
=======================
Native event exporters and ticketing integrations for the enterprise SOC:

* **CEF**   (ArcSight Common Event Format)     — Splunk / QRadar / ArcSight
* **LEEF**  (IBM Log Event Extended Format)    — QRadar native
* **Syslog** (RFC 5424 / RFC 3164 framing)     — Wazuh / Elastic / generic SIEM
* **Jira / ServiceNow** REST ticket creation with field mapping

All exporters share one canonical alert dict -> external format mapping.
"""

from __future__ import annotations

import json
import logging
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

CEF_SEVERITY_MAP = {"low": 2, "medium": 5, "high": 8, "critical": 10}
CEF_CLASS_MAP = {
    "c2": "C2 Traffic", "lateral_movement": "Lateral Movement",
    "scanning": "Network Scanning", "exfiltration": "Data Exfiltration",
    "shadow_ai": "Unauthorized AI Usage", "malware": "Malware Activity",
    "correlation": "Suspicious Activity",
}


# --------------------------------------------------------------------------- #
# CEF exporter
# --------------------------------------------------------------------------- #
def formatCef(alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None,
              deviceVendor: str = "P22-Security", deviceProduct: str = "P22-NDR") -> str:
    """Encode one alert as a CEF 1.0 message body (without syslog header)."""
    severity = CEF_SEVERITY_MAP.get(str(alert.get("riskLevel", "low")).lower(), 5)
    name = (incident or {}).get("title") or CEF_CLASS_MAP.get((incident or {}).get("kind", ""),
                                                              "Encrypted Threat Detected")
    extensionParts = [
        f"src={alert.get('srcIp', '0.0.0.0')}",
        f"dst={alert.get('dstIp', '0.0.0.0')}",
        f"spt={alert.get('srcPort', 0)}",
        f"dpt={alert.get('dstPort', 0)}",
        f"proto={6 if alert.get('protocol', 'tcp') == 'tcp' else 17}",
        f"rt={int(float(alert.get('timestamp', time.time())) * 1000)}",
        f"cs1Label=FlowId cs1={alert.get('flowId', '')}",
        f"cs2Label=JA4 cs2={alert.get('ja4', '')}",
        f"cs3Label=SNI cs3={alert.get('sni', '')}",
        f"cs4Label=RouterTier cs4={alert.get('routerTier', '')}",
        f"cn1Label=ThreatScore cn1={int(float(alert.get('threatScore', 0)) * 100)}",
        f"cn2Label=Confidence cn2={int(float(alert.get('confidence', 0)) * 100)}",
        f"cat={CEF_CLASS_MAP.get((incident or {}).get('kind', ''), 'Network Threat')}",
        f"dvchost={alert.get('sensorId', 'p22-sensor')}",
    ]
    extension = " ".join(extensionParts)
    escapedName = name.replace("|", "\\|").replace("\\", "\\\\")
    return (
        f"CEF:0|{deviceVendor}|{deviceProduct}|2.0.0|"
        f"{(incident or {}).get('kind', 'THREAT')}|{escapedName}|{severity}|{extension}"
    )


# --------------------------------------------------------------------------- #
# LEEF exporter
# --------------------------------------------------------------------------- #
def formatLeef(alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None,
               vendor: str = "P22-Security", product: str = "P22-NDR") -> str:
    """Encode one alert as a LEEF 2.0 message body."""
    severity = {"low": 2, "medium": 4, "high": 7, "critical": 9}.get(
        str(alert.get("riskLevel", "low")).lower(), 4)
    header = (
        f"LEEF:2.0|{vendor}|{product}|2.0.0|"
        f"{(incident or {}).get('kind', 'THREAT')}\t"
        f"{severity}\t{int(float(alert.get('timestamp', time.time())))}"
    )
    attributes = "\t".join([
        f"src={alert.get('srcIp', '0.0.0.0')}",
        f"dst={alert.get('dstIp', '0.0.0.0')}",
        f"srcPort={alert.get('srcPort', 0)}",
        f"dstPort={alert.get('dstPort', 0)}",
        f"flowId={alert.get('flowId', '')}",
        f"ja4={alert.get('ja4', '')}",
        f"sni={alert.get('sni', '')}",
        f"threatScore={float(alert.get('threatScore', 0)):.3f}",
        f"riskLevel={alert.get('riskLevel', '')}",
        f"cat={CEF_CLASS_MAP.get((incident or {}).get('kind', ''), 'Network Threat')}",
    ])
    return f"{header}\t{attributes}"


# --------------------------------------------------------------------------- #
# Syslog exporter (RFC5424)
# --------------------------------------------------------------------------- #
class SyslogExporter:
    """RFC 5424 (TLS or UDP) syslog export for Wazuh / Elastic / QRadar."""

    def __init__(self, host: str = "127.0.0.1", port: int = 514,
                 protocol: str = "udp", tls: bool = False,
                 facility: int = 16, hostname: Optional[str] = None,
                 caCert: str = "", clientCert: str = "", clientKey: str = "") -> None:
        self.host = host
        self.port = port
        self.protocol = protocol.lower()
        self.tls = tls
        self.facility = facility
        self.hostname = hostname or socket.gethostname()
        self._tlsArgs: Dict[str, Any] = {}
        if tls and caCert:
            self._tlsArgs = {"cert": (clientCert, clientKey)} if clientCert else {}
            import ssl as _ssl
            self._sslContext = _ssl.create_default_context(cafile=caCert)

    def send(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None,
             fmt: str = "cef") -> bool:
        body = formatCef(alert, incident) if fmt == "cef" else formatLeef(alert, incident)
        pri = (self.facility * 8) + 5  # NOTICE
        msg = f"<{pri}>1 {time.strftime('%Y-%m-%dT%H:%M:%S%z', time.gmtime())} {self.hostname} p22-ndr - - {body}"
        try:
            if self.protocol == "tcp":
                with self._openSocket() as sock:
                    sock.sendall(msg.encode())
            else:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.sendto(msg.encode(), (self.host, self.port))
                sock.close()
            return True
        except Exception as exc:
            logger.warning("syslog send failed: %s", exc)
            return False

    def _openSocket(self):
        if self.tls:
            raw = socket.create_connection((self.host, self.port), timeout=5)
            ctx = getattr(self, "_sslContext", None) or __import__("ssl").create_default_context()
            return ctx.wrap_socket(raw, server_hostname=self.host)
        return socket.create_connection((self.host, self.port), timeout=5)


class SiemRouter:
    """Fan-out alerts to all configured SIEM destinations."""

    def __init__(self, exporters: Optional[List[Any]] = None) -> None:
        self.exporters = exporters or []

    def addExporter(self, exporter: Any) -> None:
        self.exporters.append(exporter)

    def export(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        results = {}
        for exporter in self.exporters:
            name = type(exporter).__name__
            try:
                if isinstance(exporter, SyslogExporter):
                    results[name] = exporter.send(alert, incident)
                elif hasattr(exporter, "sendHttp"):
                    results[name] = exporter.sendHttp(alert, incident)
                else:
                    results[name] = "skipped (no transport)"
            except Exception as exc:
                results[name] = f"error: {exc}"
        return results


class HttpEventCollectorExporter:
    """Splunk HEC / Elastic _bulk style JSON exporter."""

    def __init__(self, endpoint: str, token: str = "", index: str = "p22-ndr") -> None:
        self.endpoint = endpoint
        self.token = token
        self.index = index

    def sendHttp(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None) -> Any:
        import requests
        payload = {
            "index": self.index,
            "sourcetype": "p22:ndr:alert",
            "time": float(alert.get("timestamp", time.time())),
            "event": {**alert, "incident": incident or {}},
        }
        headers = {"Authorization": f"Splunk {self.token}"} if self.token else {}
        resp = requests.post(self.endpoint, json=payload, headers=headers, timeout=5)
        return resp.status_code


# --------------------------------------------------------------------------- #
# ITSM ticket connectors
# --------------------------------------------------------------------------- #
@dataclass
class TicketResult:
    system: str
    ticketId: str
    url: str
    status: str

    def toDict(self) -> Dict[str, str]:
        return {"system": self.system, "ticketId": self.ticketId,
                "url": self.url, "status": self.status}


class JiraConnector:
    """Jira REST API v3 ticket creation for incidents."""

    def __init__(self, baseUrl: str, email: str, apiToken: str,
                 projectKey: str = "SOC", issueType: str = "Incident") -> None:
        self.baseUrl = baseUrl.rstrip("/")
        self.auth = (email, apiToken)
        self.projectKey = projectKey
        self.issueType = issueType

    def createTicket(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None,
                     narrative: str = "") -> TicketResult:
        import requests
        summary = f"[P22] {(incident or {}).get('title', 'Encrypted threat')} — {alert.get('srcIp', '')}"
        description = (
            f"Incident: {(incident or {}).get('incidentId', 'n/a')}\n"
            f"Host: {alert.get('srcIp')} -> {alert.get('dstIp')}:{alert.get('dstPort')}\n"
            f"Risk: {alert.get('riskLevel')} (score {alert.get('threatScore')})\n"
            f"JA4: {alert.get('ja4', 'n/a')}\nSNI: {alert.get('sni', 'n/a')}\n\n"
            f"{narrative or (incident or {}).get('summary', '')}"
        )
        payload = {
            "fields": {
                "project": {"key": self.projectKey},
                "summary": summary[:250],
                "description": description[:32000],
                "issuetype": {"name": self.issueType},
                "labels": ["p22-ndr", f"risk-{alert.get('riskLevel', 'unknown')}"],
            }
        }
        try:
            resp = requests.post(f"{self.baseUrl}/rest/api/3/issue", json=payload,
                                 auth=self.auth, timeout=8)
            if resp.status_code in (200, 201):
                data = resp.json()
                return TicketResult("jira", data.get("key", ""), f"{self.baseUrl}/browse/{data.get('key')}", "created")
            return TicketResult("jira", "", "", f"error {resp.status_code}")
        except Exception as exc:
            return TicketResult("jira", "", "", f"error: {exc}")


class ServiceNowConnector:
    """ServiceNow Table API incident creation."""

    def __init__(self, instanceUrl: str, username: str, password: str,
                 assignmentGroup: str = "SOC") -> None:
        self.instanceUrl = instanceUrl.rstrip("/")
        self.auth = (username, password)
        self.assignmentGroup = assignmentGroup

    def createTicket(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None,
                     narrative: str = "") -> TicketResult:
        import requests
        payload = {
            "short_description": f"[P22] {(incident or {}).get('title', 'Encrypted threat')} — {alert.get('srcIp', '')}",
            "description": narrative or (incident or {}).get("summary", ""),
            "impact": {"critical": "1", "high": "2", "medium": "3", "low": "3"}.get(
                str(alert.get("riskLevel", "low")).lower(), "3"),
            "urgency": {"critical": "1", "high": "1", "medium": "2", "low": "3"}.get(
                str(alert.get("riskLevel", "low")).lower(), "3"),
            "assignment_group": self.assignmentGroup,
            "category": "network",
            "subcategory": "encrypted-traffic-ids",
        }
        try:
            resp = requests.post(f"{self.instanceUrl}/api/now/table/incident",
                                 json=payload, auth=self.auth,
                                 headers={"Accept": "application/json"}, timeout=8)
            if resp.status_code in (200, 201):
                data = resp.json().get("result", {})
                return TicketResult("servicenow", data.get("number", ""),
                                    f"{self.instanceUrl}/nav_to.do?uri=incident.do?sysparm_query=number={data.get('number')}",
                                    "created")
            return TicketResult("servicenow", "", "", f"error {resp.status_code}")
        except Exception as exc:
            return TicketResult("servicenow", "", "", f"error: {exc}")
