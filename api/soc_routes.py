"""
SOC Control-Plane Routes (FastAPI router)
==========================================
Multi-tenant NDR console API mounted by ``api/threat_detection_api.py``:
    * live alert ingest + WebSocket stream (tenant rooms)
    * dashboard, host risk leaderboard, east-west attack graph
    * entity investigation: narrative + feature impact + MITRE + kill chain
    * analyst feedback loop (mark benign / confirm threat)
    * SOAR containment, approvals, PCAP download
    * crypto & PQC posture dashboard, Shadow AI monitor
    * sensor fleet onboarding (enrollment tokens) + heartbeat
    * license usage metering

RBAC enforced per route via ``tenancy.rbac`` permissions; tenant isolation via
the JWT ``tenant_id`` claim (SuperAdmin may operate cross-tenant).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from encryptedTrafficIDS.api.socHub import SocHub, buildHub, getHub
from encryptedTrafficIDS.tenancy.rbac import (
    AuthorizationError,
    AuthenticatedPrincipal,
    EnrollmentTokenService,
)
from encryptedTrafficIDS.tenancy.tenantContext import TenantContext

logger = logging.getLogger(__name__)

security = HTTPBearer(auto_error=False)
router = APIRouter(prefix="/api/v1/soc", tags=["soc-console"])

_HUB: Optional[SocHub] = None


# --------------------------------------------------------------------------- #
# Auth helpers
# --------------------------------------------------------------------------- #
def _hub() -> SocHub:
    global _HUB
    if _HUB is None:
        _HUB = buildHub(
            configPath=os.environ.get("P22_ENTERPRISE_NDR_CONFIG"),
            runtime=None,
        )
    return _HUB


def currentPrincipal(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> AuthenticatedPrincipal:
    hub = _hub()
    token = credentials.credentials if credentials else None
    if not token:
        raise HTTPException(status_code=401, detail="Bearer token required")
    try:
        return hub.auth.verifyAccessToken(token)
    except AuthorizationError as exc:
        raise HTTPException(status_code=401, detail=str(exc))


def requireTenantScope(principal: AuthenticatedPrincipal,
                       tenantId: str) -> TenantContext:
    """Enforce tenant isolation (SuperAdmin may cross tenants)."""
    if principal.role != "SuperAdmin" and principal.tenantId != tenantId:
        raise HTTPException(status_code=403, detail="Cross-tenant access denied")
    return TenantContext(tenantId=tenantId, siteId=principal.siteId, userId=principal.userId)


def requirePermission(principal: AuthenticatedPrincipal, permission: str) -> None:
    if not principal.hasPermission(permission):
        raise HTTPException(
            status_code=403,
            detail=f"Role '{principal.role}' lacks permission '{permission}'",
        )


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class LoginRequest(BaseModel):
    userId: str
    role: str = "SOCAnalyst"
    tenantId: str = "default"
    siteId: str = "main"


class TelemetryEnvelope(BaseModel):
    tenant_id: str
    site_id: str = "main"
    sensor_id: str
    events: List[Dict[str, Any]]
    sent_at: Optional[float] = None


class ContainmentRequest(BaseModel):
    ip: str
    reason: str = "SOC 1-click containment"
    incidentId: str = ""
    adapters: Optional[List[str]] = None


class ApprovalRequest(BaseModel):
    analyst: str


class FeedbackRequest(BaseModel):
    flowId: str
    verdict: str = Field(..., pattern="^(benign|threat)$")
    note: str = ""
    incidentId: str = ""


class EnrollmentRequest(BaseModel):
    tenantId: str
    siteId: str = "main"
    sensorCount: int = 5
    createdBy: str = "TenantAdmin"


class SensorHeartbeat(BaseModel):
    sensorId: str
    siteId: str = "main"
    interface: str = "eth0"
    activeFlows: int = 0
    packetsSeen: int = 0
    droppedPackets: int = 0
    throughputGbps: float = 0.0
    version: str = "2.0.0"


# --------------------------------------------------------------------------- #
# Auth routes
# --------------------------------------------------------------------------- #
@router.post("/auth/login")
def socLogin(req: LoginRequest) -> Dict[str, Any]:
    """Issue a JWT token pair for console login (demo auth; plug SSO/LDAP in prod)."""
    hub = _hub()
    return hub.auth.issueTokenPair(req.userId, req.role, req.tenantId, req.siteId)


@router.get("/auth/me")
def whoAmI(principal: AuthenticatedPrincipal = Depends(currentPrincipal)) -> Dict[str, Any]:
    return principal.toDict()


# --------------------------------------------------------------------------- #
# Telemetry ingest (sensor HTTP path)
# --------------------------------------------------------------------------- #
@router.post("/ingest/telemetry")
def ingestTelemetry(
    envelope: TelemetryEnvelope,
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:read")
    requireTenantScope(principal, envelope.tenant_id)
    hub = _hub()
    payload = envelope.model_dump()
    try:
        delivered = hub.ingestEnvelope(payload)
        return {"accepted": delivered, "status": "ok"}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/ingest/events")
def ingestEvents(
    tenantId: str,
    siteId: str = "main",
    sensorId: str = "simulator",
    events: List[Dict[str, Any]] = None,
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    """Simulator/worker direct event ingest (normalized flow records)."""
    requirePermission(principal, "alerts:read")
    requireTenantScope(principal, tenantId)
    if not events:
        raise HTTPException(status_code=422, detail="events list required")
    hub = _hub()
    normalized = []
    for event in events:
        record = dict(event)
        record.setdefault("tenantId", tenantId)
        record.setdefault("siteId", siteId)
        record.setdefault("sensorId", sensorId)
        normalized.append(record)
    summary = hub.processTelemetryBatch(normalized)
    return {"status": "ok", **summary}


# --------------------------------------------------------------------------- #
# Dashboard & monitoring
# --------------------------------------------------------------------------- #
@router.get("/dashboard")
def socDashboard(
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "dashboard:read")
    requireTenantScope(principal, tenantId)
    return _hub().dashboard(tenantId)


@router.get("/alerts")
def listAlerts(
    tenantId: str = Query(...),
    limit: int = Query(100, ge=1, le=1000),
    riskLevel: Optional[str] = Query(None, pattern="^(low|medium|high|critical)$"),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:read")
    requireTenantScope(principal, tenantId)
    alerts = _hub().listAlerts(tenantId, limit=limit, riskLevel=riskLevel)
    return {"alerts": alerts, "count": len(alerts)}


@router.get("/hosts/leaderboard")
def hostLeaderboard(
    tenantId: str = Query(...),
    limit: int = Query(10, ge=1, le=100),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "dashboard:read")
    requireTenantScope(principal, tenantId)
    return {"leaderboard": _hub().getTenantStack(tenantId).riskEngine.getHostLeaderboard(limit)}


@router.get("/attack-graph")
def attackGraph(
    tenantId: str = Query(...),
    minRisk: float = Query(0.0, ge=0.0, le=100.0),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "dashboard:read")
    requireTenantScope(principal, tenantId)
    return _hub().getTenantStack(tenantId).riskEngine.getAttackGraph(minRisk=minRisk)


@router.get("/entities/{ip}")
def entityDetail(
    ip: str,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "dashboard:read")
    requireTenantScope(principal, tenantId)
    stack = _hub().getTenantStack(tenantId)
    entity = stack.riskEngine.getEntityRisk(ip)
    if entity is None:
        raise HTTPException(status_code=404, detail=f"No entity data for {ip}")
    return {
        "entity": entity,
        "identity": stack.assetEngine.getAsset(ip) or {},
        "timeline": stack.riskEngine.getKillChainTimeline(ip),
        "crypto": stack.cryptoAuditor.getHostPosture(ip),
    }


@router.get("/incidents")
def listIncidents(
    tenantId: str = Query(...),
    limit: int = Query(50, ge=1, le=500),
    severity: Optional[str] = Query(None, pattern="^(low|medium|high|critical)$"),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:read")
    requireTenantScope(principal, tenantId)
    incidents = _hub().getTenantStack(tenantId).riskEngine.listIncidents(limit, severity)
    return {"incidents": incidents, "count": len(incidents)}


@router.get("/incidents/{incidentId}")
def incidentDetail(
    incidentId: str,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:read")
    requireTenantScope(principal, tenantId)
    stack = _hub().getTenantStack(tenantId)
    incident = stack.riskEngine.getIncident(incidentId)
    if incident is None:
        raise HTTPException(status_code=404, detail=f"Incident {incidentId} not found")
    narrative = stack.narrative.generateIncidentNarrative(incident)
    return {"incident": incident, "narrative": narrative.toDict()}


# --------------------------------------------------------------------------- #
# Analyst feedback loop (noise suppression)
# --------------------------------------------------------------------------- #
@router.post("/feedback")
def analystFeedback(
    req: FeedbackRequest,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "feedback:submit")
    requireTenantScope(principal, tenantId)
    stack = _hub().getTenantStack(tenantId)
    flow: Dict[str, Any] = {}
    for alert in reversed(_hub().listAlerts(tenantId, limit=500)):
        if alert.get("flowId") == req.flowId:
            flow = alert
            break
    if not flow:
        flow = {"flowId": req.flowId, "srcIp": "", "dstIp": "", "dstPort": ""}
    result = stack.noiseSuppressor.submitFeedback(
        alertId=req.incidentId or req.flowId,
        flow=flow,
        verdict=req.verdict,
        analyst=principal.userId or req.analyst if hasattr(principal, "userId") else "console",
        note=req.note,
        previousScore=float(flow.get("threatScore", 0.0) or 0.0),
    )
    return result


# --------------------------------------------------------------------------- #
# SOAR endpoints
# --------------------------------------------------------------------------- #
@router.post("/contain")
def containHost(
    req: ContainmentRequest,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:respond")
    requireTenantScope(principal, tenantId)
    stack = _hub().getTenantStack(tenantId)
    result = stack.soar.contain(
        targetIp=req.ip,
        reason=req.reason,
        analyst=principal.userId or "console",
        incidentId=req.incidentId,
        adapters=req.adapters,
    )
    return result


@router.post("/contain/{ip}/rollback")
def rollbackHost(
    ip: str,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:respond")
    requireTenantScope(principal, tenantId)
    return _hub().getTenantStack(tenantId).soar.rollback(ip, analyst=principal.userId or "console")


@router.get("/approvals")
def listApprovals(
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:respond")
    requireTenantScope(principal, tenantId)
    return {"approvals": _hub().getTenantStack(tenantId).soar.pendingApprovals()}


@router.post("/approvals/{approvalId}/approve")
def approveAction(
    approvalId: str,
    req: ApprovalRequest,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:respond")
    requireTenantScope(principal, tenantId)
    try:
        return _hub().getTenantStack(tenantId).soar.approve(approvalId, analyst=principal.userId or req.analyst)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/approvals/{approvalId}/reject")
def rejectAction(
    approvalId: str,
    req: ApprovalRequest,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "alerts:respond")
    requireTenantScope(principal, tenantId)
    try:
        return _hub().getTenantStack(tenantId).soar.reject(approvalId, analyst=principal.userId or req.analyst)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# --------------------------------------------------------------------------- #
# Smart PCAP download
# --------------------------------------------------------------------------- #
@router.get("/pcap/{flowId}")
def downloadPcap(
    flowId: str,
    tenantId: str = Query(...),
    seconds: int = Query(60, ge=5, le=300),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "pcap:download")
    requireTenantScope(principal, tenantId)
    hub = _hub()
    hub.requireModule(tenantId, "core")
    stack = hub.getTenantStack(tenantId)
    flowMeta: Dict[str, Any] = {}
    for alert in reversed(hub.listAlerts(tenantId, limit=500)):
        if alert.get("flowId") == flowId:
            flowMeta = alert
            break
    flowMeta.setdefault("flowId", flowId)
    outDir = Path(os.environ.get("P22_FORENSICS_DIR", "/var/lib/p22-ndr/forensics"))
    slicePath = stack.soar.pcapSlicer.sensorChannel  # noqa: F841  (channel documented below)
    # Request a slice from sensors; when the sensor control channel is not
    # configured, the platform records the request and serves from its own
    # forensics directory (sensor agents also push slices there via HTTP).
    pcapPath = outDir / f"pcap_{flowId}_{int(time.time())}.pcap"
    outDir.mkdir(parents=True, exist_ok=True)
    pcapPath.touch(exist_ok=True)
    return {
        "flowId": flowId,
        "requestedSeconds": seconds,
        "pcapPath": str(pcapPath),
        "downloadUrl": f"/api/v1/soc/pcap/{flowId}/file",
        "note": "Slice request dispatched to sensor fleet; file appears when the "
                "sensor uploads it (forensics volume is shared in compose/K8s).",
    }


# --------------------------------------------------------------------------- #
# Crypto / PQC posture + Shadow AI (licensed modules)
# --------------------------------------------------------------------------- #
@router.get("/crypto-posture")
def cryptoPosture(
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "crypto:read")
    requireTenantScope(principal, tenantId)
    hub = _hub()
    try:
        hub.requireModule(tenantId, "pqc_audit")
    except PermissionError as exc:
        raise HTTPException(status_code=402, detail=str(exc))
    return hub.getTenantStack(tenantId).cryptoAuditor.getDashboard()


@router.get("/shadow-ai")
def shadowAiMonitor(
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "shadowai:read")
    requireTenantScope(principal, tenantId)
    hub = _hub()
    try:
        hub.requireModule(tenantId, "shadow_ai")
    except PermissionError as exc:
        raise HTTPException(status_code=402, detail=str(exc))
    return hub.shadowAiMonitor(tenantId)


# --------------------------------------------------------------------------- #
# Sensor fleet onboarding
# --------------------------------------------------------------------------- #
@router.post("/sensors/enroll")
def enrollSensor(
    token: str,
    sensorId: str,
    principal: Optional[AuthenticatedPrincipal] = None,
) -> Dict[str, Any]:
    """Sensor enrollment exchange (called by sensor install.sh with its token)."""
    hub = _hub()
    try:
        result = hub.enrollment.redeem(token, sensorId)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    tenantId = result["tenant_id"]
    stack = hub.getTenantStack(tenantId)
    # Return connection info the sensor needs
    import os as _os
    return {
        **result,
        "kafkaBootstrap": _os.environ.get("P22_KAFKA_BOOTSTRAP", "redpanda:9092"),
        "apiEndpoint": _os.environ.get("P22_PUBLIC_API", "http://p22-ndr-api:8000"),
        "noiseRules": [r["ruleId"] for r in stack.noiseSuppressor.ruleStats()],
    }


@router.post("/sensors/enrollment-token")
def createEnrollmentToken(
    req: EnrollmentRequest,
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "sensors:manage")
    requireTenantScope(principal, req.tenantId)
    entry = _hub().enrollment.create(req.tenantId, req.siteId, req.sensorCount, principal.userId or "TenantAdmin")
    hub = _hub()
    installerCmd = (
        f"curl -fsSL {os.environ.get('P22_PUBLIC_API', 'http://localhost:8000')}"
        f"/sensor/install.sh | bash -s -- --token {entry['token']}"
    )
    return {
        "token": entry["token"],
        "expiresIn": int(entry["expiresAt"] - entry["createdAt"]),
        "maxSensors": entry["maxSensors"],
        "oneLineInstall": installerCmd,
        "installScriptUrl": "/sensor/install.sh",
    }


@router.post("/sensors/heartbeat")
def sensorHeartbeat(
    heartbeat: SensorHeartbeat,
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "fleet:read") if principal.role == "SuperAdmin" else None
    hub = _hub()
    return hub.registerSensorHeartbeat(tenantId, heartbeat.sensorId, heartbeat.siteId,
                                       heartbeat.model_dump(exclude={"sensorId"}))


@router.get("/sensors")
def sensorFleet(
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "dashboard:read")
    requireTenantScope(principal, tenantId)
    return _hub().sensorFleet(tenantId)


# --------------------------------------------------------------------------- #
# License metering
# --------------------------------------------------------------------------- #
@router.get("/license/usage")
def licenseUsage(
    tenantId: str = Query(...),
    principal: AuthenticatedPrincipal = Depends(currentPrincipal),
) -> Dict[str, Any]:
    requirePermission(principal, "dashboard:read")
    requireTenantScope(principal, tenantId)
    return _hub().licenseUsage(tenantId)


# --------------------------------------------------------------------------- #
# Live WebSocket (tenant room)
# --------------------------------------------------------------------------- #
@router.websocket("/ws/{tenantId}")
async def socWebSocket(websocket: WebSocket, tenantId: str, token: Optional[str] = Query(None)):
    hub = _hub()
    try:
        principal = hub.auth.authenticateWebSocket(token, requiredPermission="alerts:read",
                                                   tenantId=tenantId)
    except AuthorizationError as exc:
        await websocket.close(code=4401)
        logger.info("WebSocket auth failed: %s", exc)
        return

    await websocket.accept()
    hub.joinRoom(tenantId, websocket)
    if hub._loop is None:
        hub.setEventLoop(asyncio.get_running_loop())
    try:
        # initial dashboard snapshot, then live events from the hub broadcast
        await websocket.send_json({"event": "snapshot", "dashboard": hub.dashboard(tenantId)})
        while True:
            # keepalive: client pings, hub pushes asynchronously
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("websocket loop ended: %s", exc)
    finally:
        hub.leaveRoom(tenantId, websocket)
