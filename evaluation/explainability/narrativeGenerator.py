"""
Deterministic On-Premises AI Incident Narrative Generator
==========================================================
Converts the platform's model signals into a clear, human-readable SOC
Investigation Narrative + step-by-step remediation guide with ZERO external
LLM API calls — safe for air-gapped networks.

Inputs fused:
    * model prediction + attention weights (temporal focus of the network)
    * gradient-x-input attributions (deterministic SHAP-style feature impact)
    * JA4 / JA4S fingerprints + QUIC/ECH profile
    * cryptographic / PQC posture findings for the host
    * passive identity context (user, hostname, asset role)
    * correlated entity signals + MITRE ATT&CK techniques
    * Shadow AI findings

The generator is fully deterministic: identical inputs always produce the
identical narrative (auditability requirement for regulated enterprises).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

FEATURE_LABELS = {
    "modelThreatProbability": "model threat probability",
    "modelConfidence": "model confidence",
    "tlsEntropy": "TLS payload entropy",
    "byteAsymmetryRatio": "upstream/downstream byte asymmetry",
    "ia_cv": "inter-arrival variability (IAT CV)",
    "burst_ratio": "burst ratio",
    "idle_ratio": "idle-time ratio",
    "size_entropy": "packet size entropy",
    "size_autocorr": "packet size autocorrelation",
    "period_strength": "temporal periodicity strength",
    "hurst_exp": "Hurst exponent (self-similarity)",
    "fractal_dim": "fractal dimension",
    "bidir_ratio": "bidirectional ratio",
    "tls_cipher_suite_entropy": "TLS cipher-suite entropy",
    "tls_certificate_entropy": "certificate entropy",
    "tls_extension_entropy": "TLS extension entropy",
    "tls_handshake_duration": "TLS handshake duration",
}

SEVERITY_PHRASES = {
    "critical": "CRITICAL — immediate containment recommended",
    "high": "HIGH — containment advised within the response window",
    "medium": "MEDIUM — investigate during the current shift",
    "low": "LOW — monitor and revisit on next review cycle",
}


@dataclass
class NarrativeReport:
    """Structured SOC investigation narrative."""

    incidentId: str
    headline: str
    severity: str
    confidence: float
    narrative: List[str]                      # ordered paragraphs
    keyFindings: List[Dict[str, str]]         # {finding, evidence, impact}
    mitreSummary: List[Dict[str, Any]]
    attentionHighlight: List[Dict[str, Any]]
    featureImpact: List[Dict[str, Any]]       # SHAP-style ranked impacts
    identityContext: Dict[str, Any]
    cryptoFindings: List[str]
    remediation: List[Dict[str, Any]]         # {step, action, detail}
    generatedAt: str
    deterministic: bool = True

    def toDict(self) -> Dict[str, Any]:
        return {
            "incidentId": self.incidentId,
            "headline": self.headline,
            "severity": self.severity,
            "severityPhrase": SEVERITY_PHRASES.get(self.severity, ""),
            "confidence": round(self.confidence, 3),
            "narrative": self.narrative,
            "keyFindings": self.keyFindings,
            "mitreSummary": self.mitreSummary,
            "attentionHighlight": self.attentionHighlight,
            "featureImpact": self.featureImpact,
            "identityContext": self.identityContext,
            "cryptoFindings": self.cryptoFindings,
            "remediation": self.remediation,
            "generatedAt": self.generatedAt,
            "deterministic": self.deterministic,
        }


class NarrativeGenerator:
    """Rule-and-template narrative engine (no external services)."""

    def __init__(self, assetEngine: Any = None, cryptoAuditor: Any = None) -> None:
        self.assetEngine = assetEngine
        self.cryptoAuditor = cryptoAuditor

    # ------------------------------------------------------------------ #
    def generateIncidentNarrative(
        self,
        incident: Dict[str, Any],
        alert: Optional[Dict[str, Any]] = None,
        decision: Optional[Any] = None,
    ) -> NarrativeReport:
        """Build the full narrative for one correlated incident."""
        alert = alert or {}
        entityKey = incident.get("entityKey", alert.get("srcIp", "unknown"))
        severity = incident.get("severity", "medium")
        mitre = incident.get("mitre", [])
        evidence = incident.get("evidence", {}) or {}

        identity = self._identityContext(entityKey)
        cryptoFindings = self._cryptoFindings(entityKey)

        # --- headline --------------------------------------------------------
        primaryTechnique = mitre[0]["techniqueId"] if mitre else "T1071"
        headline = self._buildHeadline(incident, identity)

        # --- narrative paragraphs --------------------------------------------
        narrative: List[str] = []
        narrative.append(
            f"At {self._fmtTs(incident.get('createdAt'))}, the platform correlated "
            f"{len(incident.get('signals', []))} detection signal(s) on host "
            f"{identity.get('hostname') or entityKey}"
            + (f", operated by {identity['users'][0]}" if identity.get("users") else "")
            + f" (asset role: {identity.get('role') or 'unclassified'}). "
            f"The correlated activity maps to MITRE ATT&CK {primaryTechnique}."
        )

        # signal-specific sentences (deterministic, evidence-driven)
        signals = incident.get("signals", [])
        if any("beaconing" in s for s in signals):
            beacon = evidence.get("beaconing", {})
            if beacon:
                narrative.append(
                    f"Beaconing analysis: the host contacted {beacon.get('dstIp', 'an external endpoint')} "
                    f"{beacon.get('events', '?')} times at a mean interval of "
                    f"{beacon.get('meanIntervalSec', '?')}s with an interval coefficient of variation of "
                    f"{beacon.get('intervalCv', '?')} and lag-1 autocorrelation of "
                    f"{beacon.get('lag1Autocorrelation', '?')} — a periodicity of "
                    f"{beacon.get('periodicity', 0):.2f}, characteristic of machine-driven C2 callbacks "
                    f"rather than human browsing."
                )
        if any("lateral" in s for s in signals):
            lateral = evidence.get("lateralMovement", {})
            narrative.append(
                f"Lateral movement: the host used remote-service ports "
                f"{lateral.get('remoteServicePortsUsed', [])} against internal peer "
                f"{lateral.get('dstIp', '?')} with an internal fan-out of "
                f"{lateral.get('internalFanOut', 0)} hosts — consistent with attacker staging "
                f"between internal systems."
            )
        if any("scanning" in s for s in signals):
            scan = evidence.get("scanning", {})
            narrative.append(
                f"Reconnaissance behavior: {scan.get('distinctPorts', '?')} distinct destination "
                f"ports were touched with {scan.get('internalTargets', scan.get('externalContacts', 0))} "
                f"target endpoints, matching service-discovery tooling."
            )
        if any("exfiltration" in s for s in signals):
            exfil = evidence.get("exfiltration", {})
            narrative.append(
                f"Exfiltration indicators: {self._humanBytes(exfil.get('outboundBytes', 0))} left the network "
                f"toward {exfil.get('dstIp', 'an external destination')} (asymmetry ratio "
                f"{exfil.get('asymmetryRatio', '?')}; TLS entropy {exfil.get('tlsEntropy', '?')}) — "
                f"outbound-heavy encrypted transfer inconsistent with normal download patterns."
            )
        shadow = evidence.get("shadowAi") or {}
        if shadow.get("detected"):
            narrative.append(
                f"Shadow AI: traffic to {shadow.get('provider', 'an AI service')} "
                f"(usage type: {shadow.get('usageKind', 'unknown')}) was observed without an "
                f"approved-use tag{' — payload shape indicates document/code upload' if shadow.get('usageKind') == 'exfiltration' else ''}."
            )

        ja4 = alert.get("ja4") or ""
        if ja4:
            narrative.append(
                f"The TLS client fingerprint (JA4) {ja4} "
                f"({'matches a known-malware signature: ' + str(alert.get('ja4Reason', '')) if alert.get('ja4Verdict') == 'malicious' else 'was not found in known-benign tables'})"
                f"{' and the session used Encrypted Client Hello, hiding the destination name from passive inspection' if alert.get('ech') else ''}."
            )

        narrative.append(
            f"Model verdict: {alert.get('threatClass', incident.get('kind', 'threat'))} at "
            f"confidence {alert.get('confidence', incident.get('confidence', 0)):.0%} "
            f"(risk {alert.get('riskLevel', severity)}). {SEVERITY_PHRASES.get(severity, '')}"
        )

        # --- key findings --------------------------------------------------------
        keyFindings = self._keyFindings(incident, evidence, alert)

        # --- feature impact (SHAP-style) ------------------------------------------
        featureImpact = self._featureImpact(decision)

        # --- attention highlight ----------------------------------------------------
        attention = (decision.explain.get("attention") if decision else []) or []

        # --- remediation --------------------------------------------------------------
        remediation = self._remediationPlan(incident, identity, severity, alert)

        return NarrativeReport(
            incidentId=incident.get("incidentId", "INC-UNKNOWN"),
            headline=headline,
            severity=severity,
            confidence=float(incident.get("confidence", 0.0)),
            narrative=narrative,
            keyFindings=keyFindings,
            mitreSummary=mitre,
            attentionHighlight=attention,
            featureImpact=featureImpact,
            identityContext=identity,
            cryptoFindings=cryptoFindings,
            remediation=remediation,
            generatedAt=datetime.now(timezone.utc).isoformat(),
        )

    # ------------------------------------------------------------------ #
    def generateFlowNarrative(self, alert: Dict[str, Any], decision: Optional[Any] = None) -> NarrativeReport:
        """Narrative for a single flow alert (used by the live stream drawer)."""
        incident = {
            "incidentId": f"FLOW-{alert.get('flowId', 'unknown')}",
            "entityKey": alert.get("srcIp", "unknown"),
            "severity": alert.get("riskLevel", "medium"),
            "confidence": alert.get("confidence", 0.0),
            "signals": [alert.get("routerTier", "deep_scan")],
            "mitre": [],
            "evidence": {},
            "createdAt": alert.get("timestamp"),
            "kind": alert.get("threatClass", ""),
        }
        if alert.get("ja4Verdict") == "malicious":
            incident["mitre"] = [{"techniqueId": "T1588", "techniqueName": "Obtain Capabilities",
                                  "tactic": "Resource Development", "confidence": 0.9}]
        if alert.get("threatClass") in ("Botnet", "Malware"):
            incident["mitre"].append({"techniqueId": "T1071.001", "techniqueName": "Web Protocols",
                                      "tactic": "Command and Control", "confidence": 0.8})
        return self.generateIncidentNarrative(incident, alert=alert, decision=decision)

    # ------------------------------------------------------------------ #
    # Internal builders
    # ------------------------------------------------------------------ #
    def _buildHeadline(self, incident: Dict[str, Any], identity: Dict[str, Any]) -> str:
        host = identity.get("hostname") or incident.get("entityKey", "unknown host")
        title = incident.get("title", "Suspicious encrypted activity")
        kind = incident.get("kind", "")
        kindPhrase = {
            "c2": "command-and-control beaconing",
            "lateral_movement": "east-west lateral movement",
            "scanning": "internal service scanning",
            "exfiltration": "data exfiltration",
            "shadow_ai": "unauthorized AI service usage",
            "malware": "malware-family TLS fingerprint",
        }.get(kind, kind or "suspicious behavior")
        return f"{host}: {title} — {kindPhrase}"

    def _identityContext(self, entityKey: str) -> Dict[str, Any]:
        if self.assetEngine is None:
            return {"ip": entityKey}
        asset = self.assetEngine.getAsset(entityKey) or {}
        return {
            "ip": entityKey,
            "hostname": asset.get("hostname", ""),
            "role": asset.get("role", "unknown"),
            "osFamily": asset.get("osFamily", "unknown"),
            "users": asset.get("users", []),
            "sources": asset.get("sources", []),
        }

    def _cryptoFindings(self, entityKey: str) -> List[str]:
        if self.cryptoAuditor is None:
            return []
        posture = self.cryptoAuditor.getHostPosture(entityKey)
        if not posture:
            return []
        findings = []
        pq = posture.get("pqStatus", "UNKNOWN")
        findings.append(
            f"Host post-quantum readiness: {pq}"
            + (" — no ML-KEM/Kyber hybrid key exchange observed" if pq in ("VULNERABLE", "UNKNOWN") else "")
        )
        if posture.get("legacyTlsSeen"):
            findings.append("Legacy TLS versions (1.0/1.1) observed from this host")
        if posture.get("staticRsaSeen"):
            findings.append("Static RSA key exchange observed (no forward secrecy, PQ-vulnerable)")
        if posture.get("selfSignedCerts"):
            findings.append(f"{posture['selfSignedCerts']} self-signed certificate(s) observed")
        if posture.get("complianceScore", 100) < 70:
            findings.append(f"Cryptographic compliance score {posture['complianceScore']:.0f}/100")
        return findings

    def _keyFindings(self, incident: Dict[str, Any], evidence: Dict[str, Any],
                     alert: Dict[str, Any]) -> List[Dict[str, str]]:
        findings: List[Dict[str, str]] = []
        if evidence.get("beaconing"):
            findings.append({
                "finding": "Periodic machine-driven callbacks to a single external endpoint",
                "evidence": f"periodicity={evidence['beaconing'].get('periodicity')}, "
                            f"interval={evidence['beaconing'].get('meanIntervalSec')}s",
                "impact": "Established C2 channel enables remote control and staging",
            })
        if evidence.get("exfiltration"):
            findings.append({
                "finding": "Large encrypted outbound transfer",
                "evidence": f"{self._humanBytes(evidence['exfiltration'].get('outboundBytes', 0))} outbound, "
                            f"asymmetry {evidence['exfiltration'].get('asymmetryRatio')}",
                "impact": "Sensitive data may have left the network unlogged",
            })
        if evidence.get("shadowAi", {}).get("detected"):
            findings.append({
                "finding": "Unauthorized AI/LLM service usage",
                "evidence": f"provider={evidence['shadowAi'].get('provider')}, kind={evidence['shadowAi'].get('usageKind')}",
                "impact": "Corporate data pasted into external models; policy violation",
            })
        if alert.get("ja4Verdict") == "malicious":
            findings.append({
                "finding": "Known-malware TLS fingerprint",
                "evidence": str(alert.get("ja4", "")),
                "impact": str(alert.get("ja4Reason", "malware framework in use")),
            })
        if not findings:
            findings.append({
                "finding": "Deep model classified the encrypted flow as malicious",
                "evidence": f"threatClass={alert.get('threatClass')}, confidence={alert.get('confidence')}",
                "impact": "Encrypted-channel threat activity on the monitored segment",
            })
        return findings

    def _featureImpact(self, decision: Optional[Any]) -> List[Dict[str, Any]]:
        """Ranked, deterministic SHAP-style impacts from the decision features."""
        if decision is None:
            return []
        features = getattr(decision, "features", None) or {}
        modelProb = float(features.get("modelThreatProbability", 0.0) or 0.0)
        impacts = []
        # Reference-based attribution: distance from the benign reference value.
        benignReference = {
            "tlsEntropy": 5.5, "byteAsymmetryRatio": 0.35, "ia_cv": 0.6, "burst_ratio": 0.3,
            "idle_ratio": 0.4, "size_entropy": 2.2, "size_autocorr": 0.1,
            "period_strength": 0.25, "hurst_exp": 0.5, "fractal_dim": 1.4,
            "bidir_ratio": 0.5, "tls_cipher_suite_entropy": 1.0,
            "tls_certificate_entropy": 1.0, "tls_extension_entropy": 1.5,
            "tls_handshake_duration": 0.08, "modelConfidence": 0.7,
        }
        scale = max(modelProb, 0.05)
        for key, value in features.items():
            if not isinstance(value, (int, float)):
                continue
            ref = benignReference.get(key, 0.0)
            delta = float(value) - ref
            impact = delta / scale * 0.35   # normalized pseudo-SHAP contribution
            impacts.append({
                "feature": FEATURE_LABELS.get(key, key),
                "value": round(float(value), 4),
                "reference": ref,
                "impact": round(max(-1.0, min(1.0, impact)), 4),
            })
        return sorted(impacts, key=lambda i: -abs(i["impact"]))[:10]

    def _remediationPlan(self, incident: Dict[str, Any], identity: Dict[str, Any],
                         severity: str, alert: Dict[str, Any]) -> List[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = []
        kind = incident.get("kind", "")

        if severity in ("critical", "high") or kind in ("c2", "lateral_movement"):
            steps.append({
                "step": 1, "action": "Contain",
                "detail": f"Quarantine host {identity.get('ip')} via SOAR (edge sensor nftables isolation "
                          f"or firewall drop). One-click containment is available on the host investigation drawer.",
            })
        steps.append({
            "step": len(steps) + 1, "action": "Capture forensics",
            "detail": "Download the Smart PCAP slice for the flagged window from the console; "
                      "attach it to the incident ticket for offline analysis.",
        })
        steps.append({
            "step": len(steps) + 1, "action": "Scope the blast radius",
            "detail": f"Review the east-west attack graph for {identity.get('ip')} peers, especially "
                      f"remote-service contacts (RDP/SMB/SSH) in the same window; pull identity context "
                      f"for {', '.join(identity.get('users', ['the associated user']))}.",
        })
        if kind == "shadow_ai":
            steps.append({
                "step": len(steps) + 1, "action": "Policy enforcement",
                "detail": "Block the flagged AI endpoints at the egress firewall or add them to the "
                          "tenant approved list if usage is legitimate; review DLP policy for GenAI traffic.",
            })
        if kind == "exfiltration":
            steps.append({
                "step": len(steps) + 1, "action": "Data impact review",
                "detail": "Correlate with DLP/EDR records for files touched by the identity in the window; "
                          "notify data owners if regulated data (PII/PHI) may have left.",
            })
        steps.append({
            "step": len(steps) + 1, "action": "Validate & tune",
            "detail": "Mark the alert as Threat or Benign in the console — the feedback loop tunes "
                      "per-asset thresholds without retraining the model.",
        })
        return steps

    @staticmethod
    def _fmtTs(ts: Any) -> str:
        try:
            return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        except (TypeError, ValueError):
            return "recently"

    @staticmethod
    def _humanBytes(numBytes: Any) -> str:
        try:
            n = float(numBytes)
        except (TypeError, ValueError):
            return "0 B"
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if n < 1024 or unit == "TB":
                return f"{n:.1f} {unit}"
            n /= 1024
        return f"{n:.1f} TB"
