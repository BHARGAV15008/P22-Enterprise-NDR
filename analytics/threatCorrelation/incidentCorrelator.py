"""
Host-Centric Threat Correlation & MITRE ATT&CK Mapping for P22 Enterprise NDR.

Groups raw flow alerts into Host-Centric Incidents with unified
Threat & Certainty Scores (0-100) and MITRE ATT&CK Tactics & Techniques.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


MITRE_RULES = {
    "c2": ("TA0011", "Command and Control", "T1071", "Application Layer Protocol"),
    "encrypted_c2": ("TA0011", "Command and Control", "T1573", "Encrypted Channel"),
    "lateral_movement": ("TA0008", "Lateral Movement", "T1021", "Remote Services"),
    "exfiltration": ("TA0010", "Exfiltration", "T1048", "Exfiltration Over Alternative Protocol"),
    "discovery": ("TA0007", "Discovery", "T1046", "Network Service Discovery"),
    "credential_access": ("TA0006", "Credential Access", "T1557", "Adversary-in-the-Middle"),
}


@dataclass
class HostIncident:
    """Host-centric security incident aggregating correlated flow alerts."""

    incident_id: str
    host_ip: str
    threat_score: int  # 0 - 100
    certainty_score: int  # 0 - 100
    severity: str  # low | medium | high | critical
    status: str = "open"  # open | contained | resolved
    alert_count: int = 0
    mitre_techniques: List[Dict[str, str]] = field(default_factory=list)
    targeted_peers: Set[str] = field(default_factory=set)
    signals: List[str] = field(default_factory=list)
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "host_ip": self.host_ip,
            "threat_score": self.threat_score,
            "certainty_score": self.certainty_score,
            "severity": self.severity,
            "status": self.status,
            "alert_count": self.alert_count,
            "mitre_techniques": self.mitre_techniques,
            "targeted_peers": sorted(self.targeted_peers),
            "signals": self.signals[-20:],
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
        }


class IncidentCorrelator:
    """Correlates flow-level alerts into host-centric incidents with MITRE ATT&CK tags."""

    def __init__(self, incident_window_sec: float = 3600.0, min_threat_score: int = 40) -> None:
        self.incident_window_sec = incident_window_sec
        self.min_threat_score = min_threat_score
        self.incidents: Dict[str, HostIncident] = {}

    @staticmethod
    def _map_mitre(signals: List[str], is_east_west: bool) -> List[Dict[str, str]]:
        keys: Set[str] = set()
        joined = " ".join(signals).lower()
        if "ja4" in joined or "beacon" in joined or "sni" in joined:
            keys.add("c2")
            keys.add("encrypted_c2")
        if is_east_west or "lateral" in joined or "smb" in joined or "rdp" in joined:
            keys.add("lateral_movement")
        if "exfil" in joined or "volume_spike" in joined:
            keys.add("exfiltration")
        if "scan" in joined:
            keys.add("discovery")
        if "cert" in joined or "weak_sig" in joined:
            keys.add("credential_access")

        mapped: List[Dict[str, str]] = []
        for k in sorted(keys):
            tac_id, tac_name, tech_id, tech_name = MITRE_RULES[k]
            mapped.append({
                "tactic_id": tac_id,
                "tactic": tac_name,
                "technique_id": tech_id,
                "technique": tech_name,
            })
        return mapped

    def ingest_signal(
        self,
        host_ip: str,
        dst_ip: str,
        raw_risk_0_to_1: float,
        signals: List[str],
        is_east_west: bool = False,
        now_ts: Optional[float] = None,
    ) -> Optional[HostIncident]:
        """Correlate a flow detection signal into an active host-centric incident."""
        now = now_ts or time.time()
        score_100 = int(round(max(0.0, min(1.0, raw_risk_0_to_1)) * 100))
        if score_100 < self.min_threat_score and not signals:
            return None

        existing = self.incidents.get(host_ip)
        if existing is None or (now - existing.last_seen) > self.incident_window_sec:
            inc = HostIncident(
                incident_id=f"inc_{host_ip.replace('.', '_')}_{int(now)}",
                host_ip=host_ip,
                threat_score=score_100,
                certainty_score=min(100, int(score_100 * 0.85)),
                severity="low",
                first_seen=now,
                last_seen=now,
            )
            self.incidents[host_ip] = inc
        else:
            inc = existing

        inc.alert_count += 1
        inc.last_seen = now
        inc.targeted_peers.add(dst_ip)
        for s in signals:
            if s not in inc.signals:
                inc.signals.append(s)

        # Certainty increases as independent signals & alerts corroborate
        corroboration_bonus = min(20, (inc.alert_count - 1) * 4 + len(inc.signals) * 2)
        inc.threat_score = min(100, max(inc.threat_score, score_100))
        inc.certainty_score = min(100, max(inc.certainty_score, score_100 - 10 + corroboration_bonus))
        inc.severity = (
            "critical" if inc.threat_score >= 85
            else "high" if inc.threat_score >= 65
            else "medium" if inc.threat_score >= 40
            else "low"
        )
        inc.mitre_techniques = self._map_mitre(inc.signals, is_east_west)
        return inc

    def list_incidents(self) -> List[Dict[str, Any]]:
        items = [i.to_dict() for i in self.incidents.values()]
        items.sort(key=lambda x: (x["threat_score"], x["certainty_score"]), reverse=True)
        return items
