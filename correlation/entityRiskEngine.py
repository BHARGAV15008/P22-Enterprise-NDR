"""
Stateful Entity Risk & ATT&CK Correlation Engine
=================================================
Aggregates flow-level ``ThreatPrediction`` alerts into rolling per-entity
(IP / hostname / subnet) behavioral baselines stored in Redis, and correlates
weak individual signals into high-fidelity incidents:

* **C2 Beaconing**         — inter-arrival-time autocorrelation + periodicity
* **East-West Lateral**    — internal->internal remote-service fan-out
* **Internal Scanning**    — distinctive port/destination cardinality spikes
* **Data Exfiltration**    — asymmetric outbound byte volume + TLS entropy
* **Kill-chain timeline**  — per-host ordered attack steps
* **Attack graph**         — nodes (user/host/IP) + edges (observed paths)

All state keys are tenant-namespaced via ``tenancy.namespacedKey``.
"""

from __future__ import annotations

import logging
import math
import statistics
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from encryptedTrafficIDS.tenancy.tenantContext import TenantContext, namespacedKey
from encryptedTrafficIDS.correlation.mitreMapper import MitreMapper, TechniqueMatch

logger = logging.getLogger(__name__)

REMOTE_SERVICE_PORTS = {22, 445, 139, 3389, 5985, 5986, 5900}
SCAN_PORT_FLOOR = 12          # distinct ports in window to call scanning
SCAN_MIN_INTERNAL_DST = 5
BEACON_MIN_EVENTS = 6
BEACON_PERIODICITY_MIN = 0.65
EXFIL_ASYMMETRY_RATIO = 4.0
EXFIL_MIN_OUTBOUND_BYTES = 25 * 1024 * 1024
BASELINE_WINDOW_SECONDS = 24 * 3600
BASELINE_MAX_EVENTS = 2000


@dataclass
class EntityBaseline:
    """Rolling behavioral baseline for one entity (IP or host)."""

    entityKey: str
    entityType: str = "ip"                      # ip / host / subnet
    hostname: str = ""
    userId: str = ""
    riskScore: float = 0.0
    alertsTotal: int = 0
    highRiskAlerts: int = 0
    bytesSent: int = 0
    bytesReceived: int = 0
    contacts: Dict[str, Dict[str, float]] = field(default_factory=dict)   # dstIp -> {bytes, count, lastTs, risk}
    iatSeries: Dict[str, deque] = field(default_factory=dict)             # dstIp -> deque[(ts, dir)]
    portsTouched: Dict[int, int] = field(default_factory=dict)
    internalDstCount: int = 0
    externalDstCount: int = 0
    exfilBytesOut: int = 0
    flags: Dict[str, float] = field(default_factory=dict)                 # signal -> strength
    firstSeen: float = field(default_factory=time.time)
    lastSeen: float = field(default_factory=time.time)
    timeline: deque = field(default_factory=lambda: deque(maxlen=200))

    def toDict(self) -> Dict[str, Any]:
        return {
            "entityKey": self.entityKey,
            "entityType": self.entityType,
            "hostname": self.hostname,
            "userId": self.userId,
            "riskScore": round(self.riskScore, 3),
            "alertsTotal": self.alertsTotal,
            "highRiskAlerts": self.highRiskAlerts,
            "bytesSent": self.bytesSent,
            "bytesReceived": self.bytesReceived,
            "uniqueContacts": len(self.contacts),
            "internalContacts": self.internalDstCount,
            "externalContacts": self.externalDstCount,
            "distinctPorts": len(self.portsTouched),
            "exfilBytesOut": self.exfilBytesOut,
            "flags": {k: round(v, 3) for k, v in self.flags.items()},
            "firstSeen": self.firstSeen,
            "lastSeen": self.lastSeen,
        }


@dataclass
class CorrelatedIncident:
    """A correlated multi-signal incident on one entity."""

    incidentId: str
    entityKey: str
    kind: str
    severity: str
    title: str
    summary: str
    signals: List[str]
    mitre: List[Dict[str, Any]]
    attackPath: List[Dict[str, Any]]
    evidence: Dict[str, Any]
    confidence: float
    createdAt: float
    status: str = "open"

    def toDict(self) -> Dict[str, Any]:
        return {
            "incidentId": self.incidentId,
            "entityKey": self.entityKey,
            "kind": self.kind,
            "severity": self.severity,
            "title": self.title,
            "summary": self.summary,
            "signals": self.signals,
            "mitre": self.mitre,
            "attackPath": self.attackPath,
            "evidence": self.evidence,
            "confidence": round(self.confidence, 3),
            "createdAt": self.createdAt,
            "status": self.status,
        }


class EntityRiskEngine:
    """
    Tenant-scoped entity risk correlation engine.

    Usage:
        >>> engine = EntityRiskEngine(redisClient, tenantId="acme")
        >>> result = engine.ingestAlert(alert)   # one normalized flow alert
        >>> if result["incident"]: escalateToSoar(result["incident"])
        >>> engine.getHostLeaderboard(limit=10)
        >>> engine.getAttackGraph()
    """

    def __init__(
        self,
        redisClient: Any = None,
        tenantId: str = "default",
        siteId: str = "main",
        assetEngine: Any = None,
        mitreMapper: Optional[MitreMapper] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._redis = redisClient
        self.ctx = TenantContext(tenantId=tenantId, siteId=siteId)
        self.tenantId = tenantId
        self.assetEngine = assetEngine
        self.mitre = mitreMapper or MitreMapper()
        cfg = config or {}
        self._prefix = namespacedKey(self.ctx, "entities")
        self._incidentsPrefix = namespacedKey(self.ctx, "incidents")

        self._beaconMinEvents = int(cfg.get("beaconMinEvents", BEACON_MIN_EVENTS))
        self._beaconPeriodicityMin = float(cfg.get("beaconPeriodicityMin", BEACON_PERIODICITY_MIN))
        self._scanPortFloor = int(cfg.get("scanPortFloor", SCAN_PORT_FLOOR))
        self._exfilRatio = float(cfg.get("exfilAsymmetryRatio", EXFIL_ASYMMETRY_RATIO))
        self._exfilMinBytes = int(cfg.get("exfilMinOutboundBytes", EXFIL_MIN_OUTBOUND_BYTES))
        self._windowSeconds = int(cfg.get("baselineWindowSeconds", BASELINE_WINDOW_SECONDS))

        self._lock = threading.RLock()
        self._entities: Dict[str, EntityBaseline] = {}
        self._incidents: Dict[str, CorrelatedIncident] = {}
        self._edges: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._incidentCounter = 0

    # ------------------------------------------------------------------ #
    # Flow telemetry observation (structural detectors — model-independent)
    # ------------------------------------------------------------------ #
    def observeFlow(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ingest one raw flow record (no model verdict required) and run the
        STRUCTURAL detectors on entity baselines:

            * C2 beaconing          — periodicity of flow-start IATs per (src,dst)
            * lateral movement      — internal->internal remote-service fan-out
            * internal scanning     — distinct-port cardinality on one source
            * data exfiltration     — outbound volume asymmetry per contact

        This is the primary high-throughput path (every flow, model-free);
        :meth:`ingestAlert` remains the model-verdict enrichment path.
        """
        now = float(flow.get("timestamp") or time.time())
        srcIp = str(flow.get("srcIp") or flow.get("src_ip") or "0.0.0.0")
        dstIp = str(flow.get("dstIp") or flow.get("dst_ip") or "0.0.0.0")
        dstPort = int(flow.get("dstPort", flow.get("dst_port", 0)) or 0)
        bytesC2S = int(flow.get("bytesC2S", flow.get("bytes_c2s", 0)) or 0)
        bytesS2C = int(flow.get("bytesS2C", flow.get("bytes_s2c", 0)) or 0)
        srcInternal = bool(flow.get("srcInternal", flow.get("src_internal", True)))
        dstInternal = bool(flow.get("dstInternal", flow.get("dst_internal", False)))
        c2sIats = flow.get("c2sIats") or []

        with self._lock:
            src = self._getEntity(srcIp, "ip")
            src.lastSeen = now
            contact = src.contacts.setdefault(dstIp, {"bytes": 0.0, "count": 0.0, "lastTs": 0.0, "risk": 0.0})
            contact["bytes"] += bytesC2S
            contact["count"] += 1
            contact["lastTs"] = now
            src.portsTouched[dstPort] = src.portsTouched.get(dstPort, 0) + 1
            if dstInternal:
                src.internalDstCount += 1
            else:
                src.externalDstCount += 1
            src.bytesSent += bytesC2S
            src.bytesReceived += bytesS2C

            # flow-start IAT series per (src -> dst) for beaconing
            lastFlowTs = contact.get("lastFlowTs")
            if lastFlowTs is None or (now - lastFlowTs) >= 1.0:
                series = src.iatSeries.setdefault(dstIp, deque(maxlen=256))
                series.append(now)
            contact["lastFlowTs"] = now

            signals: Dict[str, Dict[str, Any]] = {}
            evidence: Dict[str, Any] = {}

            # 1. beaconing from flow-start cadence
            beaconStrength, beaconEvidence = self._detectBeaconing(src, dstIp, now, flow)
            if beaconStrength > 0:
                key = "c2_beaconing_encrypted" if (flow.get("ja4") or flow.get("ech") or flow.get("isQuic")) else "c2_beaconing"
                signals[key] = {
                    "strength": beaconStrength,
                    "protocol": "quic" if flow.get("isQuic") else ("dns" if dstPort == 53 else "tls"),
                    "evidence": beaconEvidence,
                }
                evidence["beaconing"] = beaconEvidence

            # 2. lateral movement fan-out (structural; role-aware suppression)
            if (srcInternal and dstInternal and dstPort in REMOTE_SERVICE_PORTS
                    and str(flow.get("assetRole", "")) != "backup_server"
                    and self._assetRole(srcIp) != "backup_server"):
                lateralStrength, lateralEvidence = self._detectLateralMovement(
                    src, dstIp, dstPort, srcInternal, dstInternal, threatScore=0.55)
                if lateralStrength >= 0.45:
                    protoMap = {3389: "rdp", 445: "smb", 139: "smb", 22: "ssh", 5985: "winrm", 5986: "winrm"}
                    signals["lateral_movement"] = {
                        "strength": lateralStrength,
                        "protocol": protoMap.get(dstPort, "smb"),
                        "evidence": lateralEvidence,
                    }
                    evidence["lateralMovement"] = lateralEvidence

            # 3. internal scanning (structural, port cardinality)
            if srcInternal and dstInternal:
                scanStrength, scanEvidence = self._detectScanning(src, srcInternal, dstInternal)
                if scanStrength > 0:
                    signals["internal_scanning"] = {"strength": scanStrength, "evidence": scanEvidence}
                    evidence["scanning"] = scanEvidence

            # 4. exfiltration (volume asymmetry)
            exfilStrength, exfilEvidence = self._detectExfiltration(src, dstIp, bytesC2S, flow)
            if exfilStrength > 0:
                signals["data_exfiltration_web" if flow.get("sni") else "data_exfiltration"] = {
                    "strength": exfilStrength,
                    "protocol": "https" if flow.get("sni") else "",
                    "evidence": exfilEvidence,
                }
                evidence["exfiltration"] = exfilEvidence

            incident = None
            if signals:
                src.riskScore = min(100.0, src.riskScore * 0.97 + 12.0 * max(v["strength"] for v in signals.values()))
                incident = self._maybeCreateIncident(src, signals, evidence, flow)
                if incident is not None:
                    self._incidents[incident.incidentId] = incident
                    self._persistIncident(incident)

            self._persistEntity(src)
            return {"signals": {k: round(v["strength"], 3) for k, v in signals.items()},
                    "incident": incident.toDict() if incident else None}

    # ------------------------------------------------------------------ #
    # Alert ingestion (called from router / stream consumer / API)
    # ------------------------------------------------------------------ #
    def ingestAlert(self, alert: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ingest one normalized flow alert and update entity state.

        Expected keys (missing keys tolerated):
            flowId, srcIp, dstIp, srcPort, dstPort, protocol, timestamp,
            threatScore, threatClass, confidence, riskLevel,
            bytesC2S, bytesS2C, pktsC2S, pktsS2C, durationSec,
            srcInternal, dstInternal, sni, ja4, tlsVersion, ech, sensorId,
            userId (optional identity attribution)
        """
        now = float(alert.get("timestamp") or time.time())
        srcIp = str(alert.get("srcIp") or alert.get("src_ip") or "0.0.0.0")
        dstIp = str(alert.get("dstIp") or alert.get("dst_ip") or "0.0.0.0")
        threatScore = float(alert.get("threatScore", alert.get("threat_score", 0.0)) or 0.0)
        riskLevel = str(alert.get("riskLevel", alert.get("risk_level", "low"))).lower()
        dstPort = int(alert.get("dstPort", alert.get("dst_port", 0)) or 0)
        bytesC2S = int(alert.get("bytesC2S", alert.get("bytes_c2s", 0)) or 0)
        bytesS2C = int(alert.get("bytesS2C", alert.get("bytes_s2c", 0)) or 0)
        srcInternal = bool(alert.get("srcInternal", alert.get("src_internal", True)))
        dstInternal = bool(alert.get("dstInternal", alert.get("dst_internal", False)))

        with self._lock:
            src = self._getEntity(srcIp, "ip")
            dst = self._getEntity(dstIp, "ip")
            hostname = self._resolveHostname(srcIp)
            if hostname and not src.hostname:
                src.hostname = hostname
            userId = str(alert.get("userId") or self._resolveUser(srcIp) or "")
            if userId and not src.userId:
                src.userId = userId

            # ---- update baselines -------------------------------------------
            src.alertsTotal += 1
            src.lastSeen = now
            if riskLevel in ("high", "critical"):
                src.highRiskAlerts += 1
            contact = src.contacts.setdefault(dstIp, {"bytes": 0.0, "count": 0.0, "lastTs": 0.0, "risk": 0.0})
            contact["bytes"] += bytesC2S
            contact["count"] += 1
            contact["lastTs"] = now
            contact["risk"] = max(contact["risk"], threatScore)
            src.portsTouched[dstPort] = src.portsTouched.get(dstPort, 0) + 1
            if dstInternal:
                src.internalDstCount += 1
            else:
                src.externalDstCount += 1
            src.bytesSent += bytesC2S
            src.bytesReceived += bytesS2C
            dst.bytesReceived += bytesC2S
            dst.bytesSent += bytesS2C
            dst.lastSeen = now

            # IAT series for beaconing (per src->dst pair)
            series = src.iatSeries.setdefault(dstIp, deque(maxlen=256))
            series.append(now)

            # ---- attack graph edge ------------------------------------------
            edgeKind = "east-west" if (srcInternal and dstInternal) else "north-south"
            edgeKey = (srcIp, dstIp, edgeKind)
            edge = self._edges.setdefault(edgeKey, {
                "src": srcIp, "dst": dstIp, "kind": edgeKind,
                "port": dstPort, "count": 0, "bytes": 0,
                "risk": 0.0, "lastTs": now,
            })
            edge["count"] += 1
            edge["bytes"] += bytesC2S
            edge["risk"] = max(edge["risk"], threatScore)
            edge["lastTs"] = now
            if userId:
                edge["user"] = userId
            if alert.get("sni"):
                edge["sni"] = alert["sni"]

            # ---- detectors -----------------------------------------------------
            signals: Dict[str, Dict[str, Any]] = {}
            evidence: Dict[str, Any] = {}

            beaconStrength, beaconEvidence = self._detectBeaconing(src, dstIp, now, alert)
            if beaconStrength > 0:
                protocol = "quic" if alert.get("ech") or alert.get("isQuic") else (
                    "dns" if dstPort == 53 else "tls"
                )
                key = "c2_beaconing_encrypted" if alert.get("ja4") or protocol == "tls" else "c2_beaconing"
                signals[key] = {"strength": beaconStrength, "protocol": protocol,
                                "evidence": beaconEvidence}
                evidence["beaconing"] = beaconEvidence

            lateralStrength, lateralEvidence = self._detectLateralMovement(src, dstIp, dstPort, srcInternal, dstInternal, threatScore)
            if lateralStrength > 0:
                protoMap = {3389: "rdp", 445: "smb", 139: "smb", 22: "ssh", 5985: "winrm", 5986: "winrm"}
                signals["lateral_movement"] = {
                    "strength": lateralStrength,
                    "protocol": protoMap.get(dstPort, "smb" if dstPort == 445 else ""),
                    "evidence": lateralEvidence,
                }
                evidence["lateralMovement"] = lateralEvidence

            scanStrength, scanEvidence = self._detectScanning(src, srcInternal, dstInternal)
            if scanStrength > 0:
                signals["internal_scanning" if dstInternal else "new_infrastructure_contact"] = {
                    "strength": scanStrength, "evidence": scanEvidence}
                evidence["scanning"] = scanEvidence

            exfilStrength, exfilEvidence = self._detectExfiltration(src, dstIp, bytesC2S, alert)
            if exfilStrength > 0:
                signals["data_exfiltration_web" if alert.get("sni") else "data_exfiltration"] = {
                    "strength": exfilStrength,
                    "protocol": "https" if alert.get("sni") else "",
                    "evidence": exfilEvidence,
                }
                evidence["exfiltration"] = exfilEvidence

            if str(alert.get("ja4Verdict", "")) == "malicious":
                signals["malicious_ja4"] = {
                    "strength": max(0.9, threatScore),
                    "evidence": [str(alert.get("ja4Reason", "known malicious JA4"))],
                }

            shadowAi = alert.get("shadowAi") or {}
            if shadowAi.get("detected"):
                signals["shadow_ai_usage"] = {
                    "strength": min(1.0, float(shadowAi.get("riskScore", 0.7))),
                    "evidence": shadowAi.get("evidence", []),
                }
                evidence["shadowAi"] = shadowAi

            # ---- risk score update (EWMA + level boost) ------------------------
            levelBoost = {"low": 0.02, "medium": 0.08, "high": 0.25, "critical": 0.5}.get(riskLevel, 0.02)
            src.riskScore = min(100.0, src.riskScore * 0.92 + (threatScore * 100 * 0.3) + levelBoost * 40)
            if src.riskScore < 1:
                src.riskScore = max(src.riskScore, threatScore * 100 * 0.5)

            # ---- timeline entry -------------------------------------------------
            if threatScore >= 0.5 or signals:
                src.timeline.append({
                    "ts": now,
                    "flowId": alert.get("flowId", ""),
                    "dstIp": dstIp,
                    "dstPort": dstPort,
                    "threatScore": threatScore,
                    "riskLevel": riskLevel,
                    "threatClass": alert.get("threatClass", alert.get("threat_class", "")),
                    "signals": list(signals.keys()),
                })

            self._persistEntity(src)
            self._persistEntity(dst)

            # ---- correlated incident --------------------------------------------
            incident = None
            if signals:
                incident = self._maybeCreateIncident(src, signals, evidence, alert)
                if incident is not None:
                    self._incidents[incident.incidentId] = incident
                    self._persistIncident(incident)
                    for step in incident.attackPath:
                        self._timelineAppend(src, step)

            return {
                "srcEntity": src.toDict(),
                "dstEntity": dst.toDict(),
                "signals": {k: {"strength": round(v["strength"], 3)} for k, v in signals.items()},
                "incident": incident.toDict() if incident else None,
            }

    # ------------------------------------------------------------------ #
    # Detectors
    # ------------------------------------------------------------------ #
    def _detectBeaconing(self, src: EntityBaseline, dstIp: str, now: float,
                         alert: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        series = src.iatSeries.get(dstIp)
        if not series or len(series) < self._beaconMinEvents:
            return 0.0, {}
        iats = [series[i] - series[i - 1] for i in range(1, len(series))]
        window = now - series[0]
        if window <= 0:
            return 0.0, {}
        if len(iats) < self._beaconMinEvents - 1:
            return 0.0, {}

        mean = statistics.fmean(iats)
        if mean <= 0:
            return 0.0, {}
        # Normalize: bursts clustered inside a couple of seconds are chatter
        if window < mean * len(iats) * 0.8:
            return 0.0, {}

        cv = statistics.pstdev(iats) / mean
        # autocorrelation at lag 1 on the IAT series
        centered = [v - mean for v in iats]
        denom = sum(c * c for c in centered)
        lag1 = 0.0
        if denom > 0 and len(centered) > 2:
            lag1 = sum(centered[i] * centered[i + 1] for i in range(len(centered) - 1)) / denom

        regularity = math.exp(-cv)
        periodicity = max(regularity * 0.7 + max(lag1, 0.0) * 0.5, 0.0)
        periodicity = min(1.0, periodicity)

        evidence = {
            "dstIp": dstIp,
            "events": len(series),
            "meanIntervalSec": round(mean, 2),
            "intervalCv": round(cv, 3),
            "lag1Autocorrelation": round(lag1, 3),
            "periodicity": round(periodicity, 3),
            "windowSeconds": round(window, 1),
        }
        if periodicity >= self._beaconPeriodicityMin:
            return periodicity, evidence
        return 0.0, {}

    def _detectLateralMovement(self, src: EntityBaseline, dstIp: str, dstPort: int,
                               srcInternal: bool, dstInternal: bool,
                               threatScore: float) -> Tuple[float, Dict[str, Any]]:
        if not (srcInternal and dstInternal):
            return 0.0, {}
        if dstPort not in REMOTE_SERVICE_PORTS:
            return 0.0, {}
        remoteServicesUsed = sum(
            1 for p in src.portsTouched if p in REMOTE_SERVICE_PORTS
        )
        internalFanOut = sum(
            1 for c in src.contacts
            if self._isInternalIp(c) and src.contacts[c]["count"] >= 2
        )
        strength = 0.0
        if threatScore >= 0.5:
            strength += 0.45
        if remoteServicesUsed >= 2:
            strength += 0.2
        if internalFanOut >= 3:
            strength += 0.2
        if dstPort == 445 and threatScore >= 0.7:
            strength += 0.15
        evidence = {
            "dstIp": dstIp, "dstPort": dstPort,
            "remoteServicePortsUsed": [p for p in src.portsTouched if p in REMOTE_SERVICE_PORTS],
            "internalFanOut": internalFanOut,
        }
        return min(1.0, strength), evidence

    def _detectScanning(self, src: EntityBaseline, srcInternal: bool,
                        dstInternal: bool) -> Tuple[float, Dict[str, Any]]:
        distinctPorts = len(src.portsTouched)
        if not srcInternal or distinctPorts < self._scanPortFloor:
            return 0.0, {}
        if dstInternal:
            internalTargets = src.internalDstCount
            if internalTargets < SCAN_MIN_INTERNAL_DST:
                return 0.0, {}
            strength = min(1.0, 0.4 + 0.06 * (distinctPorts - self._scanPortFloor))
            return strength, {
                "distinctPorts": distinctPorts,
                "internalTargets": internalTargets,
                "topPorts": sorted(src.portsTouched.items(), key=lambda kv: -kv[1])[:10],
            }
        # external: new-infrastructure contact pattern
        strength = min(1.0, 0.3 + 0.04 * (distinctPorts - self._scanPortFloor))
        return strength, {"distinctPorts": distinctPorts, "externalContacts": src.externalDstCount}

    def _detectExfiltration(self, src: EntityBaseline, dstIp: str, bytesC2S: int,
                            alert: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        contact = src.contacts.get(dstIp)
        if contact is None:
            return 0.0, {}
        totalOut = contact["bytes"]
        totalIn = max(src.bytesReceived, 1)
        asymmetry = totalOut / totalIn
        if totalOut < self._exfilMinBytes or asymmetry < self._exfilRatio:
            return 0.0, {}

        tlsEntropy = float(alert.get("tlsEntropy", 0.0) or 0.0)
        strength = 0.35
        if asymmetry >= self._exfilRatio * 2:
            strength += 0.25
        if tlsEntropy >= 6.5:
            strength += 0.2
        if alert.get("ech") or alert.get("isQuic"):
            strength += 0.1
        evidence = {
            "dstIp": dstIp,
            "outboundBytes": int(totalOut),
            "asymmetryRatio": round(asymmetry, 2),
            "tlsEntropy": tlsEntropy,
        }
        return min(1.0, strength), evidence

    # ------------------------------------------------------------------ #
    # Incident creation
    # ------------------------------------------------------------------ #
    INCIDENT_DEDUP_WINDOW_SEC = 600.0

    def _maybeCreateIncident(
        self,
        src: EntityBaseline,
        signals: Dict[str, Dict[str, Any]],
        evidence: Dict[str, Any],
        alert: Dict[str, Any],
    ) -> Optional[CorrelatedIncident]:
        matches = self.mitre.mapSignals(signals)
        if not matches:
            return None

        maxStrength = max(v["strength"] for v in signals.values())
        primarySignal = max(signals.items(), key=lambda kv: kv[1]["strength"])[0]

        # ---- deduplication: one OPEN incident per (entity, kind) per window ----
        kind = {
            "c2_beaconing_encrypted": "c2", "c2_beaconing": "c2",
            "lateral_movement": "lateral_movement", "internal_scanning": "scanning",
            "data_exfiltration": "exfiltration", "data_exfiltration_web": "exfiltration",
            "shadow_ai_usage": "shadow_ai", "malicious_ja4": "malware",
            "new_infrastructure_contact": "recon",
        }.get(primarySignal, "correlation")
        now = time.time()
        for existing in self._incidents.values():
            if (existing.entityKey == src.entityKey and existing.kind == kind
                    and existing.status == "open"
                    and now - existing.createdAt <= self.INCIDENT_DEDUP_WINDOW_SEC):
                # refresh the existing incident instead of creating a duplicate
                existing.confidence = max(existing.confidence, maxStrength)
                existing.evidence.update(evidence)
                for sig in signals:
                    if sig not in existing.signals:
                        existing.signals.append(sig)
                return existing  # caller treats as correlated but no duplicate record

        severityBySignal = {
            "c2_beaconing_encrypted": "critical", "c2_beaconing": "high",
            "lateral_movement": "critical" if maxStrength > 0.8 else "high",
            "internal_scanning": "medium",
            "data_exfiltration": "critical", "data_exfiltration_web": "critical",
            "shadow_ai_usage": "high", "malicious_ja4": "critical",
            "new_infrastructure_contact": "medium", "deceptive_encrypted_sni": "high",
        }
        severity = severityBySignal.get(primarySignal, "medium" if maxStrength > 0.7 else "low")

        titles = {
            "c2_beaconing_encrypted": "Encrypted C2 beaconing detected",
            "c2_beaconing": "C2 beaconing detected",
            "lateral_movement": "East-west lateral movement in progress",
            "internal_scanning": "Internal service scanning detected",
            "data_exfiltration": "Large outbound data transfer (possible exfiltration)",
            "data_exfiltration_web": "Encrypted channel data exfiltration suspected",
            "shadow_ai_usage": "Unauthorized AI/LLM service usage with data egress",
            "malicious_ja4": "Known malware TLS fingerprint observed",
            "new_infrastructure_contact": "New external infrastructure contact",
        }
        kindMap = {
            "c2_beaconing_encrypted": "c2", "c2_beaconing": "c2",
            "lateral_movement": "lateral_movement", "internal_scanning": "scanning",
            "data_exfiltration": "exfiltration", "data_exfiltration_web": "exfiltration",
            "shadow_ai_usage": "shadow_ai", "malicious_ja4": "malware",
            "new_infrastructure_contact": "recon",
        }

        self._incidentCounter += 1
        incidentId = f"INC-{self.tenantId.upper()}-{int(time.time())}-{self._incidentCounter:05d}"

        attackPath = self._buildAttackPath(src, alert, matches)
        summaryBits = [
            f"Host {src.hostname or src.entityKey} ({src.userId or 'identity unknown'})",
            f"primary signal: {primarySignal} (strength {maxStrength:.2f})",
            f"MITRE: {', '.join(m.techniqueId for m in matches[:4])}",
        ]

        return CorrelatedIncident(
            incidentId=incidentId,
            entityKey=src.entityKey,
            kind=kindMap.get(primarySignal, "correlation"),
            severity=severity,
            title=titles.get(primarySignal, "Correlated threat activity"),
            summary="; ".join(summaryBits),
            signals=list(signals.keys()),
            mitre=[m.toDict() for m in matches],
            attackPath=attackPath,
            evidence=evidence,
            confidence=maxStrength,
            createdAt=time.time(),
        )

    def _buildAttackPath(self, src: EntityBaseline, alert: Dict[str, Any],
                         matches: List[TechniqueMatch]) -> List[Dict[str, Any]]:
        dstIp = str(alert.get("dstIp") or alert.get("dst_ip") or "")
        path = [
            {"step": 1, "node": "user", "label": src.userId or "unknown user", "ip": src.entityKey},
            {"step": 2, "node": "host", "label": src.hostname or src.entityKey, "ip": src.entityKey,
             "riskScore": round(src.riskScore, 1)},
            {"step": 3, "node": "contact", "label": alert.get("sni") or dstIp, "ip": dstIp,
             "port": alert.get("dstPort"), "protocol": alert.get("protocol", "tcp")},
        ]
        if matches:
            path.append({
                "step": 4, "node": "technique",
                "label": f"{matches[0].techniqueId} {matches[0].techniqueName}",
                "tactic": matches[0].tactic,
            })
        return path

    # ------------------------------------------------------------------ #
    # Reporting API
    # ------------------------------------------------------------------ #
    def getEntityRisk(self, ip: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entity = self._entities.get(ip)
        return entity.toDict() if entity else None

    def getHostLeaderboard(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            entities = list(self._entities.values())
        top = sorted(entities, key=lambda e: (-e.riskScore, -e.highRiskAlerts))[:limit]
        return [
            {**e.toDict(), "recentSignals": list(e.flags.keys())}
            for e in top
        ]

    def listIncidents(self, limit: int = 100, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            incidents = list(self._incidents.values())
        if severity:
            incidents = [i for i in incidents if i.severity == severity]
        return [i.toDict() for i in sorted(incidents, key=lambda x: -x.createdAt)[:limit]]

    def getIncident(self, incidentId: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            incident = self._incidents.get(incidentId)
        return incident.toDict() if incident else None

    def updateIncidentStatus(self, incidentId: str, status: str) -> bool:
        with self._lock:
            incident = self._incidents.get(incidentId)
            if incident is None:
                return False
            incident.status = status
        self._persistIncident(incident)
        return True

    def getKillChainTimeline(self, entityIp: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            entity = self._entities.get(entityIp)
        if entity is None:
            return []
        entries = list(entity.timeline)[-limit:]
        entries.sort(key=lambda e: e.get("ts", 0))
        return entries

    def getAttackGraph(self, minRisk: float = 0.0) -> Dict[str, Any]:
        """Nodes + edges for the SOC east-west attack path visualization."""
        with self._lock:
            entities = {k: v for k, v in self._entities.items() if v.riskScore >= minRisk}
            edges = [dict(e) for e in self._edges.values()
                     if e["risk"] >= minRisk or minRisk == 0.0]

        nodes: Dict[str, Dict[str, Any]] = {}
        for entity in entities.values():
            nodes[entity.entityKey] = {
                "id": entity.entityKey,
                "type": "host",
                "hostname": entity.hostname,
                "user": entity.userId,
                "riskScore": round(entity.riskScore, 1),
                "flags": sorted(entity.flags.keys()),
            }

        edgesOut = []
        for edge in edges:
            if edge["src"] not in nodes and edge["risk"] < 0.5:
                continue
            edgesOut.append({
                "src": edge["src"], "dst": edge["dst"], "kind": edge["kind"],
                "port": edge["port"], "count": edge["count"],
                "bytes": edge["bytes"], "risk": round(edge["risk"], 3),
                "lastTs": edge["lastTs"], "user": edge.get("user", ""),
                "sni": edge.get("sni", ""),
            })
            if edge["dst"] not in nodes:
                nodes[edge["dst"]] = {
                    "id": edge["dst"], "type": "contact",
                    "hostname": "", "user": "", "riskScore": round(edge["risk"] * 100, 1),
                    "flags": [],
                }
        return {
            "nodes": list(nodes.values()),
            "edges": edgesOut,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
        }

    def correlationStats(self) -> Dict[str, Any]:
        with self._lock:
            incidents = list(self._incidents.values())
            entities = list(self._entities.values())
        bySeverity: Dict[str, int] = defaultdict(int)
        byKind: Dict[str, int] = defaultdict(int)
        for inc in incidents:
            bySeverity[inc.severity] += 1
            byKind[inc.kind] += 1
        return {
            "trackedEntities": len(entities),
            "openIncidents": sum(1 for i in incidents if i.status == "open"),
            "incidentsBySeverity": dict(bySeverity),
            "incidentsByKind": dict(byKind),
            "attackGraphEdges": len(self._edges),
        }

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _getEntity(self, key: str, entityType: str) -> EntityBaseline:
        entity = self._entities.get(key)
        if entity is None:
            entity = EntityBaseline(entityKey=key, entityType=entityType)
            self._entities[key] = entity
        return entity

    def _resolveHostname(self, ip: str) -> str:
        if self.assetEngine is None:
            return ""
        asset = self.assetEngine.getAsset(ip) if hasattr(self.assetEngine, "getAsset") else None
        return (asset or {}).get("hostname", "")

    def _resolveUser(self, ip: str) -> str:
        if self.assetEngine is None:
            return ""
        if hasattr(self.assetEngine, "resolveIpToUser"):
            users = self.assetEngine.resolveIpToUser(ip)
            if users:
                return users[0]
        return ""

    def _isInternalIp(self, ip: str) -> bool:
        from encryptedTrafficIDS.tenancy.tenantContext import isInternalIp
        return isInternalIp(ip)

    def _assetRole(self, ip: str) -> str:
        """Asset role from the identity engine (backup servers, NAT, DC...)."""
        if self.assetEngine is None:
            return "unknown"
        if hasattr(self.assetEngine, "getAssetRole"):
            try:
                return self.assetEngine.getAssetRole(ip)
            except Exception:
                return "unknown"
        return "unknown"

    def _timelineAppend(self, entity: EntityBaseline, step: Dict[str, Any]) -> None:
        entity.timeline.append({
            "ts": time.time(),
            "incidentStep": step.get("step"),
            "node": step.get("node"),
            "label": step.get("label"),
        })

    def _persistEntity(self, entity: EntityBaseline) -> None:
        if self._redis is None:
            return
        try:
            import json as _json
            self._redis.set(f"{self._prefix}:{entity.entityKey}", _json.dumps(entity.toDict()))
        except Exception as exc:
            logger.debug("entity persist skipped: %s", exc)

    def _persistIncident(self, incident: CorrelatedIncident) -> None:
        if self._redis is None:
            return
        try:
            import json as _json
            self._redis.set(
                f"{self._incidentsPrefix}:{incident.incidentId}",
                _json.dumps(incident.toDict()),
            )
        except Exception as exc:
            logger.debug("incident persist skipped: %s", exc)
