"""
SOC Hub — control-plane orchestration singleton
================================================
Wires the full enterprise pipeline in one place so both the FastAPI app and
the simulator share identical behavior:

    LocalTelemetryBus / Kafka / HTTP ingest
        -> EnterpriseInferenceRouter (2-stage tiered inference)
        -> EntityRiskEngine (correlation, attack graph, MITRE)
        -> ShadowAiDetector + CryptoPostureAuditor enrichment
        -> SoarEngine (containment / approvals / notifications)
        -> NarrativeGenerator (on-prem explainability)
        -> SiemRouter (CEF/LEEF/syslog fan-out)
        -> WebSocket broadcast (tenant-scoped rooms)

Tenant isolation: every engine is per-tenant via namespaced state and the
per-request TenantContext; WebSocket rooms are keyed by tenant_id.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from encryptedTrafficIDS.api.socConfig import loadSocConfig
from encryptedTrafficIDS.correlation.assetIdentityEngine import AssetIdentityEngine
from encryptedTrafficIDS.correlation.entityRiskEngine import EntityRiskEngine
from encryptedTrafficIDS.correlation.noiseSuppressor import NoiseSuppressor
from encryptedTrafficIDS.correlation.shadowAiDetector import ShadowAiDetector
from encryptedTrafficIDS.evaluation.explainability.narrativeGenerator import NarrativeGenerator
from encryptedTrafficIDS.features.encryptedAudit.cryptoPostureAuditor import CryptoPostureAuditor
from encryptedTrafficIDS.integrations.siemExporters import SiemRouter, SyslogExporter
from encryptedTrafficIDS.licensing.licenseManager import (
    License,
    MeteringEngine,
    loadAndVerifyLicenseFile,
)
from encryptedTrafficIDS.models.export.runtimeOptimizer import OptimizedRuntime
from encryptedTrafficIDS.pipelines.enterpriseInferenceRouter import EnterpriseInferenceRouter
from encryptedTrafficIDS.response.soarEngine import SoarEngine
from encryptedTrafficIDS.tenancy.rbac import EnrollmentTokenService, JWTAuthManager
from encryptedTrafficIDS.tenancy.tenantContext import TenantContext, namespacedKey

logger = logging.getLogger(__name__)


@dataclass
class TenantStack:
    """All engines for one tenant (state isolated per tenant)."""

    tenantId: str
    router: EnterpriseInferenceRouter
    riskEngine: EntityRiskEngine
    assetEngine: AssetIdentityEngine
    noiseSuppressor: NoiseSuppressor
    shadowAi: ShadowAiDetector
    cryptoAuditor: CryptoPostureAuditor
    narrative: NarrativeGenerator
    soar: SoarEngine
    siem: SiemRouter
    metering: Optional[MeteringEngine] = None


class SocHub:
    """
    Singleton orchestration hub. Access via :func:`getHub` from API routes and
    worker processes; construct via :func:`buildHub` at startup.
    """

    def __init__(self, config: Dict[str, Any], runtime: Optional[OptimizedRuntime] = None) -> None:
        self.config = config
        self.auth = JWTAuthManager(
            secretKey=config.get("jwtSecret"),
            accessTokenTtlSeconds=int(config.get("jwtTtlSeconds", 3600)),
        )
        self.enrollment = EnrollmentTokenService()
        self.license: Optional[License] = None
        self._licenseError: str = ""
        try:
            licensePath = config.get("licenseFile")
            if licensePath:
                self.license = loadAndVerifyLicenseFile(licensePath)
        except Exception as exc:
            self._licenseError = str(exc)
            logger.warning("license not loaded: %s", exc)

        self._tenants: Dict[str, TenantStack] = {}
        self._wsRooms: Dict[str, List[Any]] = {}
        self._alerts: List[Dict[str, Any]] = []          # global ring (tenant tagged)
        self._maxAlerts = 1000
        self._lock = threading.RLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.defaultTenant = str(config.get("defaultTenantId", "default"))
        self._getOrCreateTenantStack(self.defaultTenant, runtime=runtime)

    # ------------------------------------------------------------------ #
    # Tenant stack management
    # ------------------------------------------------------------------ #
    def _getOrCreateTenantStack(self, tenantId: str,
                                runtime: Optional[OptimizedRuntime] = None) -> TenantStack:
        with self._lock:
            stack = self._tenants.get(tenantId)
            if stack is not None:
                return stack

            tenantCfg = self._tenantConfig(tenantId)
            noise = NoiseSuppressor(tenantId=tenantId)
            asset = AssetIdentityEngine(tenantId=tenantId)
            risk = EntityRiskEngine(tenantId=tenantId, assetEngine=asset, config=tenantCfg.get("correlation"))
            router = EnterpriseInferenceRouter(
                runtime=runtime,
                noiseSuppressor=noise,
                config=tenantCfg.get("router"),
            )
            shadow = ShadowAiDetector(approvedProviders=tenantCfg.get("approvedAiProviders", []))
            crypto = CryptoPostureAuditor(tenantId=tenantId)
            narrative = NarrativeGenerator(assetEngine=asset, cryptoAuditor=crypto)
            soar = SoarEngine.fromConfig(tenantCfg.get("soar", {}), tenantId=tenantId)
            siem = SiemRouter()
            for exporterCfg in tenantCfg.get("siem", {}).get("syslog", []):
                siem.addExporter(SyslogExporter(
                    host=exporterCfg.get("host", "127.0.0.1"),
                    port=int(exporterCfg.get("port", 514)),
                    protocol=exporterCfg.get("protocol", "udp"),
                ))
            metering = None
            if self.license is not None and self.license.tenantId == tenantId:
                metering = MeteringEngine(self.license)

            stack = TenantStack(
                tenantId=tenantId, router=router, riskEngine=risk, assetEngine=asset,
                noiseSuppressor=noise, shadowAi=shadow, cryptoAuditor=crypto,
                narrative=narrative, soar=soar, siem=siem, metering=metering,
            )
            router.noiseSuppressor = noise
            self._tenants[tenantId] = stack
            return stack

    def getTenantStack(self, tenantId: str) -> TenantStack:
        return self._getOrCreateTenantStack(tenantId)

    def _tenantConfig(self, tenantId: str) -> Dict[str, Any]:
        tenantsCfg = self.config.get("tenants", {})
        return tenantsCfg.get(tenantId, tenantsCfg.get("*", {}))

    # ------------------------------------------------------------------ #
    # Detection pipeline entry point (wired to telemetry bus / consumers)
    # ------------------------------------------------------------------ #
    def processTelemetryBatch(self, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Normalized flow records -> structural detectors -> router -> correlation
        -> SOAR -> SIEM/WS. Every flow passes through the model-free structural
        path (beaconing / lateral / scanning / exfil / Shadow AI / crypto
        posture); the tiered router adds model verdicts on top."""
        byTenant: Dict[str, List[Dict[str, Any]]] = {}
        for event in events:
            byTenant.setdefault(str(event.get("tenantId", self.defaultTenant)), []).append(event)

        summary = {"flows": len(events), "alerts": 0, "incidents": 0, "autoContainments": 0,
                   "shadowAiDetections": 0}
        for tenantId, tenantEvents in byTenant.items():
            stack = self.getTenantStack(tenantId)
            if stack.metering is not None:
                estGbps = self._estimateGbps(tenantEvents)
                stack.metering.recordThroughput(estGbps)

            # ---- model-free structural layer (every flow) -------------------
            for flow in tenantEvents:
                structural = stack.riskEngine.observeFlow(flow)
                if structural.get("incident"):
                    incident = structural["incident"]
                    summary["incidents"] += 1
                    payload = {"event": "incident", "incident": incident,
                               "alert": {"srcIp": flow.get("srcIp", ""), "flowId": flow.get("flowId", "")}}
                    self._broadcast(str(tenantId), payload)

                # Shadow AI analysis (every flow, cheap metadata check)
                shadow = stack.shadowAi.analyze(flow)
                if shadow.detected:
                    summary["shadowAiDetections"] += 1
                    self._recordShadowEvent(tenantId, flow, shadow)

                # Crypto posture ingestion from TLS metadata
                tlsMeta = flow.get("tls") or {}
                if tlsMeta:
                    hostIp = str(flow.get("dstIp", ""))
                    if not tlsMeta.get("serverCertificate") and flow.get("tlsEntropyFeatures"):
                        tlsMeta = dict(tlsMeta)
                        tlsMeta.setdefault("tlsVersion", flow.get("tlsVersion", ""))
                    stack.cryptoAuditor.ingestHandshake(hostIp, tlsMeta)

            # ---- tiered model inference --------------------------------------
            decisions = stack.router.classifyBatch(tenantEvents)
            for decision, flow in zip(decisions, tenantEvents):
                if decision.riskLevel == "low" and decision.tier == "fast_benign":
                    continue
                summary["alerts"] += 1
                alert = decision.toAlert(
                    tenantId=tenantId, siteId=str(flow.get("siteId", "main")),
                    sensorId=str(flow.get("sensorId", "")), flowMeta=flow,
                )
                alert = self._enrichAlert(stack, flow, alert)
                self._recordAlert(alert)

                correlation = stack.riskEngine.ingestAlert(alert)
                incident = correlation.get("incident")
                if incident:
                    summary["incidents"] += 1

                plan = stack.soar.handleAlert(alert, incident)
                if any(a.get("mode") == "auto_contain" for a in plan.get("actions", [])):
                    summary["autoContainments"] += 1
                stack.siem.export(alert, incident)

                payload = {"event": "alert", "alert": alert,
                           "incident": incident,
                           "soar": {"matchedPlaybooks": plan.get("matchedPlaybooks", [])}}
                self._broadcast(str(tenantId), payload)

        return summary

    def _recordShadowEvent(self, tenantId: str, flow: Dict[str, Any], finding: Any) -> None:
        """Record a Shadow AI detection as a first-class alert for the monitor UI."""
        shadowDict = finding.toDict()
        pseudoAlert = {
            "flowId": flow.get("flowId", ""),
            "tenantId": tenantId,
            "siteId": str(flow.get("siteId", "main")),
            "sensorId": str(flow.get("sensorId", "")),
            "timestamp": flow.get("timestamp") or time.time(),
            "srcIp": flow.get("srcIp", ""),
            "dstIp": flow.get("dstIp", ""),
            "srcPort": flow.get("srcPort", 0),
            "dstPort": flow.get("dstPort", 0),
            "protocol": flow.get("protocol", "tcp"),
            "threatScore": shadowDict.get("riskScore", 0.7),
            "threatClass": "ShadowAI",
            "confidence": shadowDict.get("riskScore", 0.7),
            "riskLevel": "high" if shadowDict.get("usageKind") == "exfiltration" else "medium",
            "bytesC2S": flow.get("bytesC2S", 0),
            "bytesS2C": flow.get("bytesS2C", 0),
            "sni": shadowDict.get("sni", ""),
            "shadowAi": shadowDict,
            "routerTier": "shadow_ai",
        }
        self._recordAlert(pseudoAlert)
        stack = self.getTenantStack(tenantId)
        correlation = stack.riskEngine.ingestAlert(pseudoAlert)
        incident = correlation.get("incident")
        if incident:
            stack.siem.export(pseudoAlert, incident)
        self._broadcast(tenantId, {"event": "alert", "alert": pseudoAlert,
                                   "incident": incident, "soar": {}})

    def _estimateGbps(self, events: List[Dict[str, Any]]) -> float:
        totalBytes = sum(
            int(e.get("bytesC2S", 0) or 0) + int(e.get("bytesS2C", 0) or 0) for e in events
        )
        return (totalBytes * 8) / 1e9  # bytes->bits / Gb over the ingest window

    def _enrichAlert(self, stack: TenantStack, flow: Dict[str, Any],
                     alert: Dict[str, Any]) -> Dict[str, Any]:
        shadow = stack.shadowAi.analyze(flow)
        if shadow.detected:
            alert["shadowAi"] = shadow.toDict()
        users = stack.assetEngine.resolveIpToUser(str(flow.get("srcIp", "")))
        if users:
            alert["userId"] = users[0]
        return alert

    def _recordAlert(self, alert: Dict[str, Any]) -> None:
        with self._lock:
            self._alerts.append(alert)
            if len(self._alerts) > self._maxAlerts:
                self._alerts = self._alerts[-self._maxAlerts:]

    # ------------------------------------------------------------------ #
    # Telemetry ingest paths
    # ------------------------------------------------------------------ #
    def ingestEnvelope(self, envelope: Dict[str, Any]) -> int:
        """HTTP ingest path used by sensors without Kafka/Redis connectivity."""
        from encryptedTrafficIDS.dataLoaders.streaming.telemetrySchemas import (
            normalizeEvent,
            validateEnvelope,
            validateEvent,
        )
        ok, reason = validateEnvelope(envelope)
        if not ok:
            raise ValueError(f"invalid envelope: {reason}")
        events = []
        for event in envelope["events"]:
            ok, _ = validateEvent(event)
            if not ok:
                continue
            events.append(normalizeEvent(event, envelope))
        if events:
            self.processTelemetryBatch(events)
        return len(events)

    # ------------------------------------------------------------------ #
    # Reporting (console backend)
    # ------------------------------------------------------------------ #
    def dashboard(self, tenantId: str) -> Dict[str, Any]:
        stack = self.getTenantStack(tenantId)
        routerStats = stack.router.routerStats()
        incidents = stack.riskEngine.listIncidents(limit=25)
        with self._lock:
            recentAlerts = [a for a in self._alerts if a.get("tenantId") == tenantId][-100:]
        return {
            "tenantId": tenantId,
            "router": routerStats,
            "risk": stack.riskEngine.correlationStats(),
            "leaderboard": stack.riskEngine.getHostLeaderboard(limit=8),
            "incidents": incidents,
            "recentAlerts": recentAlerts,
            "inventory": stack.assetEngine.inventorySummary(),
            "assets": stack.assetEngine.listAssets()[:50],
            "noise": stack.noiseSuppressor.feedbackStats(),
            "soar": stack.soar.status(),
            "crypto": stack.cryptoAuditor.getDashboard(),
            "licenseUsage": self.licenseUsage(tenantId),
            "sensorFleet": self.sensorFleet(tenantId),
            "generatedAt": time.time(),
        }

    def listAlerts(self, tenantId: str, limit: int = 100,
                   riskLevel: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            alerts = [a for a in self._alerts if a.get("tenantId") == tenantId]
        if riskLevel:
            alerts = [a for a in alerts if a.get("riskLevel") == riskLevel]
        return list(reversed(alerts[-limit:]))

    def shadowAiMonitor(self, tenantId: str) -> Dict[str, Any]:
        stack = self.getTenantStack(tenantId)
        with self._lock:
            tenantAlerts = [a for a in self._alerts if a.get("tenantId") == tenantId]
        shadowAlerts = [a for a in tenantAlerts if a.get("shadowAi", {}).get("detected")]
        byProvider: Dict[str, int] = {}
        byUsage: Dict[str, int] = {}
        for a in shadowAlerts:
            sa = a["shadowAi"]
            byProvider[sa.get("provider", "unknown")] = byProvider.get(sa.get("provider", "unknown"), 0) + 1
            byUsage[sa.get("usageKind", "unknown")] = byUsage.get(sa.get("usageKind", "unknown"), 0) + 1
        return {
            "totalDetections": len(shadowAlerts),
            "byProvider": byProvider,
            "byUsageKind": byUsage,
            "recent": shadowAlerts[-25:],
            "approvedProviders": sorted(stack.shadowAi.approvedProviders),
        }

    def sensorFleet(self, tenantId: str) -> Dict[str, Any]:
        """Fleet registry — sensors register via heartbeat (HTTP path) or Kafka."""
        with self._lock:
            registry = getattr(self, "_sensorRegistry", None) or {}
        sensors = [s for s in registry.values() if s.get("tenantId") == tenantId]
        now = time.time()
        for sensor in sensors:
            sensor["online"] = (now - sensor.get("lastHeartbeat", 0)) < 60
        return {
            "total": len(sensors),
            "online": sum(1 for s in sensors if s["online"]),
            "sensors": sensors,
        }

    def registerSensorHeartbeat(self, tenantId: str, sensorId: str, siteId: str,
                                metrics: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if not hasattr(self, "_sensorRegistry"):
                self._sensorRegistry = {}
            self._sensorRegistry[sensorId] = {
                "sensorId": sensorId, "tenantId": tenantId, "siteId": siteId,
                "lastHeartbeat": time.time(), **metrics,
            }
        return {"registered": True, "sensorId": sensorId}

    # ------------------------------------------------------------------ #
    # Licensing
    # ------------------------------------------------------------------ #
    def licenseUsage(self, tenantId: str) -> Dict[str, Any]:
        if self.license is None:
            return {"licensed": False, "error": self._licenseError or "no license file configured"}
        usage: Dict[str, Any] = {"licensed": True, "license": self.license.status()}
        stack = self._tenants.get(tenantId)
        if stack is not None and stack.metering is not None:
            usage["usage"] = stack.metering.usage()
        return usage

    def requireModule(self, tenantId: str, module: str) -> None:
        if self.license is None:
            return  # unlicensed evaluation mode: modules open
        if not self.license.hasModule(module):
            raise PermissionError(f"License does not include module '{module}'")

    # ------------------------------------------------------------------ #
    # WebSocket rooms (tenant-scoped)
    # ------------------------------------------------------------------ #
    def setEventLoop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def joinRoom(self, tenantId: str, websocket: Any) -> None:
        with self._lock:
            self._wsRooms.setdefault(tenantId, []).append(websocket)

    def leaveRoom(self, tenantId: str, websocket: Any) -> None:
        with self._lock:
            room = self._wsRooms.get(tenantId, [])
            if websocket in room:
                room.remove(websocket)

    def _broadcast(self, tenantId: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            sockets = list(self._wsRooms.get(tenantId, []))
        for websocket in sockets:
            try:
                asyncio.run_coroutine_threadsafe(
                    websocket.send_json(payload), self._loop
                )
            except Exception:
                self.leaveRoom(tenantId, websocket)


# --------------------------------------------------------------------------- #
# Module-level singleton management
# --------------------------------------------------------------------------- #
_hub: Optional[SocHub] = None
_hubLock = threading.Lock()


def buildHub(configPath: Optional[str] = None, runtime: Optional[OptimizedRuntime] = None,
             force: bool = False) -> SocHub:
    global _hub
    with _hubLock:
        if _hub is not None and not force:
            return _hub
        config = loadSocConfig(configPath)
        _hub = SocHub(config, runtime=runtime)
        return _hub


def getHub() -> SocHub:
    if _hub is None:
        return buildHub()
    return _hub
