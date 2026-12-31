"""
MITRE ATT&CK Mapper
====================
Maps correlated detection signals to MITRE ATT&CK tactics & techniques with
confidence weighting. Coverage focuses on the network-detectable matrix rows
that the platform's detectors produce (C2, lateral movement, scanning,
exfiltration, encrypted channel abuse, Shadow AI / GenAI exfiltration).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TechniqueMatch:
    techniqueId: str
    techniqueName: str
    tactic: str
    tacticId: str
    confidence: float
    evidence: List[str] = field(default_factory=list)

    def toDict(self) -> Dict[str, Any]:
        return {
            "techniqueId": self.techniqueId,
            "techniqueName": self.techniqueName,
            "tactic": self.tactic,
            "tacticId": self.tacticId,
            "confidence": round(self.confidence, 3),
            "evidence": self.evidence,
        }


# ---------------------------------------------------------------------------
# Detection-signal -> technique mapping table.
# Each rule: signal key, technique metadata, minimum signal strength.
# ---------------------------------------------------------------------------
_SIGNAL_RULES: List[Dict[str, Any]] = [
    {
        "signal": "c2_beaconing",
        "techniqueId": "T1071",
        "name": "Application Layer Protocol",
        "tactic": "Command and Control", "tacticId": "TA0011",
        "subtechniques": {
            "tls": ("T1071.001", "Web Protocols"),
            "quic": ("T1071.001", "Web Protocols"),
            "dns": ("T1071.004", "DNS"),
        },
    },
    {
        "signal": "c2_beaconing_encrypted",
        "techniqueId": "T1573",
        "name": "Encrypted Channel",
        "tactic": "Command and Control", "tacticId": "TA0011",
        "subtechniques": {},
    },
    {
        "signal": "lateral_movement",
        "techniqueId": "T1021",
        "name": "Remote Services",
        "tactic": "Lateral Movement", "tacticId": "TA0008",
        "subtechniques": {
            "smb": ("T1021.002", "SMB/Windows Admin Shares"),
            "rdp": ("T1021.001", "Remote Desktop Protocol"),
            "ssh": ("T1021.004", "SSH"),
            "winrm": ("T1021.006", "Windows Remote Management"),
        },
    },
    {
        "signal": "internal_scanning",
        "techniqueId": "T1046",
        "name": "Network Service Discovery",
        "tactic": "Discovery", "tacticId": "TA0007",
        "subtechniques": {},
    },
    {
        "signal": "data_exfiltration",
        "techniqueId": "T1041",
        "name": "Exfiltration Over C2 Channel",
        "tactic": "Exfiltration", "tacticId": "TA0010",
        "subtechniques": {},
    },
    {
        "signal": "data_exfiltration_web",
        "techniqueId": "T1048",
        "name": "Exfiltration Over Alternative Protocol",
        "tactic": "Exfiltration", "tacticId": "TA0010",
        "subtechniques": {
            "https": ("T1048.02", "Exfiltration Over Asymmetric Encrypted Non-C2 Protocol"),
            "dns": ("T1048.003", "Exfiltration Over Unencrypted Non-C2 Protocol"),
        },
    },
    {
        "signal": "dns_tunneling",
        "techniqueId": "T1071.004",
        "name": "DNS",
        "tactic": "Command and Control", "tacticId": "TA0011",
        "subtechniques": {},
    },
    {
        "signal": "shadow_ai_usage",
        "techniqueId": "T1048.02",
        "name": "Exfiltration Over Asymmetric Encrypted Non-C2 Protocol",
        "tactic": "Exfiltration", "tacticId": "TA0010",
        "subtechniques": {},
    },
    {
        "signal": "malicious_ja4",
        "techniqueId": "T1588",
        "name": "Obtain Capabilities",
        "tactic": "Resource Development", "tacticId": "TA0042",
        "subtechniques": {},
    },
    {
        "signal": "weak_crypto_posture",
        "techniqueId": "T1600",
        "name": "Weaken Encryption",
        "tactic": "Impact", "tacticId": "TAXXXX-Impact",
        "subtechniques": {},
    },
    {
        "signal": "new_infrastructure_contact",
        "techniqueId": "T1071",
        "name": "Application Layer Protocol (new external contact)",
        "tactic": "Command and Control", "tacticId": "TA0011",
        "subtechniques": {},
    },
    {
        "signal": "deceptive_encrypted_sni",
        "techniqueId": "T1090",
        "name": "Proxy",
        "tactic": "Command and Control", "tacticId": "TA0011",
        "subtechniques": {},
    },
]


class MitreMapper:
    """Converts detector signal dicts into ATT&CK technique matches."""

    def __init__(self, extraRules: Optional[List[Dict[str, Any]]] = None) -> None:
        self.rules = list(_SIGNAL_RULES)
        if extraRules:
            self.rules.extend(extraRules)

    def mapSignals(self, signals: Dict[str, Dict[str, Any]]) -> List[TechniqueMatch]:
        """
        Args:
            signals: {signalKey: {strength: 0..1, protocol: optional, evidence: [...]}}
        Returns:
            Deduplicated technique matches sorted by confidence.
        """
        matches: List[TechniqueMatch] = []
        for key, info in (signals or {}).items():
            rule = next((r for r in self.rules if r["signal"] == key), None)
            if rule is None:
                continue
            strength = float(info.get("strength", 0.0))
            if strength <= 0:
                continue
            evidence = list(info.get("evidence", []))

            proto = str(info.get("protocol", "")).lower()
            subId, subName = rule["subtechniques"].get(proto, (None, None))
            if subId:
                matches.append(TechniqueMatch(
                    techniqueId=subId, techniqueName=subName,
                    tactic=rule["tactic"], tacticId=rule["tacticId"],
                    confidence=min(1.0, strength),
                    evidence=evidence,
                ))
            # Parent technique when no sub-technique applies or both are useful
            matches.append(TechniqueMatch(
                techniqueId=rule["techniqueId"], techniqueName=rule["name"],
                tactic=rule["tactic"], tacticId=rule["tacticId"],
                confidence=min(1.0, strength * (0.9 if subId else 1.0)),
                evidence=evidence,
            ))

        # Deduplicate by techniqueId keeping the highest confidence
        best: Dict[str, TechniqueMatch] = {}
        for m in matches:
            if m.techniqueId not in best or m.confidence > best[m.techniqueId].confidence:
                best[m.techniqueId] = m
        return sorted(best.values(), key=lambda m: -m.confidence)

    @staticmethod
    def tacticsFromMatches(matches: List[TechniqueMatch]) -> List[Dict[str, str]]:
        """Ordered kill-chain view of the tactics covered by the matches."""
        order = ["Reconnaissance", "Resource Development", "Initial Access",
                 "Execution", "Persistence", "Privilege Escalation",
                 "Defense Evasion", "Credential Access", "Discovery",
                 "Lateral Movement", "Collection", "Command and Control",
                 "Exfiltration", "Impact"]
        seen: Dict[str, List[str]] = {}
        for m in matches:
            seen.setdefault(m.tactic, [])
            if m.techniqueId not in seen[m.tactic]:
                seen[m.tactic].append(m.techniqueId)
        return [
            {"tactic": t, "techniques": ids}
            for t in order if (ids := seen.get(t))
        ]
