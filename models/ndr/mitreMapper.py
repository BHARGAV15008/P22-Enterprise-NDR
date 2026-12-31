"""
MITRE ATT&CK Mapper for P22 NDR.

Maps ML threat classes, ETA anomalies, UEBA signals, and lateral movement
indicators to MITRE ATT&CK Tactics and Techniques.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class MitreTechnique:
    tactic_id: str
    tactic_name: str
    technique_id: str
    technique_name: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tactic_id": self.tactic_id,
            "tactic_name": self.tactic_name,
            "technique_id": self.technique_id,
            "technique_name": self.technique_name,
            "confidence": round(self.confidence, 3),
        }


CLASS_TO_MITRE = {
    "ddos": ("TA0040", "Impact", "T1498", "Network Denial of Service"),
    "dos": ("TA0040", "Impact", "T1499", "Endpoint Denial of Service"),
    "portscan": ("TA0007", "Discovery", "T1046", "Network Service Discovery"),
    "bot": ("TA0011", "Command and Control", "T1071.001", "Application Layer Protocol: Web Protocols"),
    "c2": ("TA0011", "Command and Control", "T1573", "Encrypted Channel"),
    "infiltration": ("TA0008", "Lateral Movement", "T1021", "Remote Services"),
    "bruteforce": ("TA0006", "Credential Access", "T1110", "Brute Force"),
    "webattack": ("TA0001", "Initial Access", "T1190", "Exploit Public-Facing Application"),
    "exfiltration": ("TA0010", "Exfiltration", "T1048", "Exfiltration Over Alternative Protocol"),
}


class MitreAttackMapper:
    """Maps NDR detection signals to MITRE ATT&CK techniques."""

    def map_detection(
        self,
        threat_class: str,
        threat_score: float,
        eta_anomalies: Optional[List[str]] = None,
        ueba_reasons: Optional[List[str]] = None,
        lateral_indicators: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        techniques: List[MitreTechnique] = []
        seen: set[str] = set()

        def _add(tac_id: str, tac: str, tech_id: str, tech: str, conf: float) -> None:
            if tech_id not in seen:
                seen.add(tech_id)
                techniques.append(MitreTechnique(tac_id, tac, tech_id, tech, conf))

        cls_key = str(threat_class).lower().replace("_", "").replace("-", "").replace(" ", "")
        for key, (tac_id, tac, tech_id, tech) in CLASS_TO_MITRE.items():
            if key in cls_key and threat_score >= 0.4:
                _add(tac_id, tac, tech_id, tech, min(0.99, threat_score))

        for anom in eta_anomalies or []:
            if "malicious_ja4" in anom or "missing_sni" in anom:
                _add("TA0011", "Command and Control", "T1573.002", "Encrypted Channel: Asymmetric Cryptography", 0.85)
            elif "cert" in anom or "weak_tls" in anom:
                _add("TA0006", "Credential Access", "T1557", "Adversary-in-the-Middle", 0.70)

        for reason in ueba_reasons or []:
            if "bytes_volume_spike" in reason:
                _add("TA0010", "Exfiltration", "T1048.002", "Exfiltration Over Asymmetric Encrypted Non-C2 Protocol", 0.78)
            elif "unseen_ja4" in reason or "off_hours" in reason:
                _add("TA0011", "Command and Control", "T1071", "Application Layer Protocol", 0.72)

        for ind in lateral_indicators or []:
            if "port_scan" in ind:
                _add("TA0007", "Discovery", "T1046", "Network Service Discovery", 0.85)
            elif "east_west" in ind:
                _add("TA0008", "Lateral Movement", "T1021", "Remote Services", 0.82)
            elif "dns_tunneling" in ind:
                _add("TA0011", "Command and Control", "T1071.004", "Application Layer Protocol: DNS", 0.75)

        return [t.to_dict() for t in techniques]
