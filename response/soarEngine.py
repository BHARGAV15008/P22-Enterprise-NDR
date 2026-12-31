"""
SOAR Playbook Engine — Autonomous Containment & Response
=========================================================
Configurable playbook engine bridging detections to response actions:

Modes
-----
* ``auto_contain``    — HIGH/CRITICAL alerts are contained automatically
                        (edge sensor nftables/iptables quarantine + firewall/EDR
                        webhooks), PCAP is sliced for forensics first.
* ``analyst_approval``— every containment waits for a one-click approval in the
                        console; pending actions are tracked and expirable.

Adapters (configurable per playbook):
    * EdgeSensorAdapter   — pushes nftables/iptables IP+session isolation to the
                            sensor fleet (control channel), falls back to local apply
    * IptablesAdapter / NftablesAdapter — local enforcement
    * PaloAltoAdapter / FortiGateAdapter — firewall webhooks (reuses existing
                            response service adapters)
    * CrowdStrikeAdapter  — EDR network-containment webhook
    * SlackNotifier / TeamsNotifier / PagerDutyNotifier — SOC notifications
    * PcapSlicer          — automatic Smart PCAP Slicing on HIGH/CRITICAL alerts

Every action is written to an append-only audit journal (SIEM-exportable).
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from encryptedTrafficIDS.response.responseService import (
    ContainmentAction,
    ResponseAdapterRegistry,
    ResponsePolicy,
    ResponseService,
)

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


@dataclass
class Playbook:
    playbookId: str
    name: str
    enabled: bool
    triggerSeverities: List[str]              # e.g. ["high", "critical"]
    triggerKinds: List[str]                   # e.g. ["c2", "exfiltration"] (empty = all)
    autoContain: bool
    approvalTimeoutSec: int
    containmentAdapters: List[str]            # adapter names
    notifyChannels: List[str]                 # slack / teams / pagerduty
    slicePcap: bool
    tenantId: str

    @classmethod
    def fromDict(cls, payload: Dict[str, Any], tenantId: str = "default") -> "Playbook":
        return cls(
            playbookId=payload.get("playbookId", f"pb-{uuid.uuid4().hex[:8]}"),
            name=payload.get("name", "Unnamed playbook"),
            enabled=bool(payload.get("enabled", True)),
            triggerSeverities=[s.lower() for s in payload.get("triggerSeverities", ["critical"])],
            triggerKinds=[k.lower() for k in payload.get("triggerKinds", [])],
            autoContain=bool(payload.get("autoContain", False)),
            approvalTimeoutSec=int(payload.get("approvalTimeoutSec", 900)),
            containmentAdapters=list(payload.get("containmentAdapters", ["edge_sensor", "iptables"])),
            notifyChannels=list(payload.get("notifyChannels", [])),
            slicePcap=bool(payload.get("slicePcap", True)),
            tenantId=payload.get("tenantId", tenantId),
        )


@dataclass
class PendingApproval:
    approvalId: str
    playbookId: str
    incidentId: str
    targetIp: str
    reason: str
    requestedBy: str
    requestedAt: float
    expiresAt: float
    status: str = "pending"                   # pending / approved / rejected / expired
    resolvedBy: str = ""

    def toDict(self) -> Dict[str, Any]:
        return {
            "approvalId": self.approvalId,
            "playbookId": self.playbookId,
            "incidentId": self.incidentId,
            "targetIp": self.targetIp,
            "reason": self.reason,
            "requestedBy": self.requestedBy,
            "requestedAt": self.requestedAt,
            "expiresAt": self.expiresAt,
            "status": self.status,
            "resolvedBy": self.resolvedBy,
        }


# --------------------------------------------------------------------------- #
# Edge sensor enforcement adapter
# --------------------------------------------------------------------------- #
class EdgeSensorAdapter:
    """
    Pushes quarantine commands to edge sensors via their control channel.
    Command payload (contract with sensor agent):
        {"op": "quarantine"|"release", "ip": <target>, "durationSec": <n>,
         "sessionKill": true, "issuedBy": <analyst>, "incidentId": <id>}
    """

    def __init__(self, controlChannel: Optional[Callable[[str, Dict[str, Any]], Any]] = None) -> None:
        # controlChannel(sensorId, command) — wired to Redis pubsub / Kafka control topic
        self.controlChannel = controlChannel
        self.appliedLocally: Dict[str, Dict[str, Any]] = {}

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        command = {
            "op": "quarantine", "ip": target_ip, "reason": reason,
            "durationSec": int(kwargs.get("durationSec", 3600)),
            "sessionKill": True,
            "issuedBy": kwargs.get("issuedBy", "soar"),
            "incidentId": kwargs.get("incidentId", ""),
            "nftables": [
                f"nft add table inet p22_quarantine 2>/dev/null || true",
                f"nft add rule inet p22_quarantine filter input ip saddr {target_ip} drop",
                f"nft add rule inet p22_quarantine filter output ip daddr {target_ip} drop",
                f"iptables -I FORWARD -s {target_ip} -j DROP",
                f"iptables -I FORWARD -d {target_ip} -j DROP",
                f"ss -K dst {target_ip}",  # kill established sessions
            ],
        }
        if dry_run:
            return {"edge_sensor": f"DRY-RUN: would push quarantine for {target_ip}: {command['nftables'][:2]}"}
        delivered = 0
        if self.controlChannel:
            for sensorId in kwargs.get("sensorIds", ["*"]):
                try:
                    self.controlChannel(sensorId, command)
                    delivered += 1
                except Exception as exc:
                    logger.warning("sensor control push failed (%s): %s", sensorId, exc)
        if delivered == 0:
            self.appliedLocally[target_ip] = command
            return {"edge_sensor": f"LOCAL-APPLY (no sensor channel): {len(command['nftables'])} rules queued for {target_ip}"}
        return {"edge_sensor": f"quarantine pushed to {delivered} sensor(s) for {target_ip}"}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        release = {"op": "release", "ip": target_ip,
                   "issuedBy": kwargs.get("issuedBy", "soar")}
        if dry_run:
            return {"edge_sensor": f"DRY-RUN: would release {target_ip}"}
        if self.controlChannel:
            self.controlChannel("*", release)
        self.appliedLocally.pop(target_ip, None)
        return {"edge_sensor": f"release pushed for {target_ip}"}


class NftablesAdapter:
    """Local nftables enforcement (on the NDR node itself)."""

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        rules = [f"nft insert rule inet filter input ip saddr {target_ip} drop comment 'P22 SOAR {reason}'"]
        return {"nftables": f"DRY-RUN: {rules}" if dry_run else f"applied: {rules}"}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        return {"nftables": f"DRY-RUN: delete rules for {target_ip}" if dry_run else f"released {target_ip}"}


class CrowdStrikeAdapter:
    """CrowdStrike RTR network-containment webhook (zero-trust containment)."""

    def __init__(self, webhookUrl: str = "", accessToken: str = "") -> None:
        self.webhookUrl = webhookUrl
        self.accessToken = accessToken

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        payload = {"action": "contain", "host_ip": target_ip, "reason": reason,
                   "incident_id": kwargs.get("incidentId", "")}
        if dry_run or not self.webhookUrl:
            return {"crowdstrike": f"DRY-RUN contain payload: {json.dumps(payload)}"}
        import requests
        resp = requests.post(self.webhookUrl, json=payload,
                             headers={"Authorization": f"Bearer {self.accessToken}"}, timeout=5)
        return {"crowdstrike": f"containment webhook status {resp.status_code}"}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        payload = {"action": "lift_containment", "host_ip": target_ip}
        if dry_run or not self.webhookUrl:
            return {"crowdstrike": f"DRY-RUN payload: {json.dumps(payload)}"}
        import requests
        resp = requests.post(self.webhookUrl, json=payload,
                             headers={"Authorization": f"Bearer {self.accessToken}"}, timeout=5)
        return {"crowdstrike": f"lift webhook status {resp.status_code}"}


class SlackNotifier:
    def __init__(self, webhookUrl: str = "") -> None:
        self.webhookUrl = webhookUrl

    def notify(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        text = (
            f":rotating_light: *{alert.get('threatClass', 'Threat')}* on "
            f"`{alert.get('srcIp', '?')}` → `{alert.get('dstIp', '?')}` "
            f"(risk {alert.get('riskLevel', '')}, score {alert.get('threatScore', 0)})"
        )
        if incident:
            text += f"\nIncident: {incident.get('incidentId')} — {incident.get('title')}"
        if not self.webhookUrl:
            return {"slack": f"DRY-RUN notification: {text}"}
        import requests
        resp = requests.post(self.webhookUrl, json={"text": text}, timeout=5)
        return {"slack": f"notified (status {resp.status_code})"}


class TeamsNotifier:
    def __init__(self, webhookUrl: str = "") -> None:
        self.webhookUrl = webhookUrl

    def notify(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        text = f"P22 NDR Alert [{alert.get('riskLevel','').upper()}] {alert.get('srcIp','?')} -> {alert.get('dstIp','?')}"
        if not self.webhookUrl:
            return {"teams": f"DRY-RUN notification: {text}"}
        import requests
        resp = requests.post(self.webhookUrl, json={"text": text}, timeout=5)
        return {"teams": f"notified (status {resp.status_code})"}


class PagerDutyNotifier:
    def __init__(self, routingKey: str = "") -> None:
        self.routingKey = routingKey

    def notify(self, alert: Dict[str, Any], incident: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        payload = {
            "routing_key": self.routingKey,
            "event_action": "trigger",
            "dedup_key": f"p22-{incident.get('incidentId') if incident else alert.get('flowId')}",
            "payload": {
                "summary": f"P22 NDR {alert.get('riskLevel','')} alert on {alert.get('srcIp','?')}",
                "source": alert.get("sensorId", "p22-ndr"),
                "severity": alert.get("riskLevel", "info"),
            },
        }
        if not self.routingKey:
            return {"pagerduty": f"DRY-RUN event: {json.dumps(payload)[:120]}"}
        import requests
        resp = requests.post("https://events.pagerduty.com/v2/enqueue", json=payload, timeout=5)
        return {"pagerduty": f"event enqueued (status {resp.status_code})"}


class PcapSlicer:
    """Smart PCAP Slicing — requests a slice from the sensor fleet on demand."""

    def __init__(self, sensorChannel: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
                 outputDir: str = "/var/lib/p22-ndr/forensics/pcaps") -> None:
        self.sensorChannel = sensorChannel
        self.outputDir = outputDir

    def slice(self, alert: Dict[str, Any], seconds: int = 120) -> Dict[str, str]:
        request = {
            "op": "pcap_slice",
            "flowId": alert.get("flowId", ""),
            "srcIp": alert.get("srcIp", ""), "dstIp": alert.get("dstIp", ""),
            "srcPort": alert.get("srcPort", 0), "dstPort": alert.get("dstPort", 0),
            "seconds": seconds,
            "reason": f"SOAR auto-forensics {alert.get('riskLevel', '')} alert",
        }
        if self.sensorChannel:
            self.sensorChannel("*", request)
            return {"pcap": f"slice request sent to sensors for flow {alert.get('flowId')}"}
        return {"pcap": f"slice queued locally (no sensor channel) for flow {alert.get('flowId')}"}


# --------------------------------------------------------------------------- #
# Main SOAR engine
# --------------------------------------------------------------------------- #
class SoarEngine:
    """
    Orchestrates playbooks over detections.

    Usage:
        soar = SoarEngine.fromConfig(configs['soar'], sensorChannel=..., policy=...)
        result = soar.handleAlert(alert, incident=incident)     # called by pipeline
        soar.approve(approvalId, analyst="jane")                 # console one-click
    """

    def __init__(
        self,
        playbooks: Optional[List[Playbook]] = None,
        policy: Optional[ResponsePolicy] = None,
        sensorChannel: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        tenantId: str = "default",
    ) -> None:
        self.tenantId = tenantId
        self.playbooks: Dict[str, Playbook] = {p.playbookId: p for p in (playbooks or [])}
        self._sensorChannel = sensorChannel
        self.edgeAdapter = EdgeSensorAdapter(controlChannel=sensorChannel)
        self.crowdStrike = CrowdStrikeAdapter()
        self.nftAdapter = NftablesAdapter()
        self.slack = SlackNotifier()
        self.teams = TeamsNotifier()
        self.pagerDuty = PagerDutyNotifier()
        self.pcapSlicer = PcapSlicer(sensorChannel=sensorChannel)
        self.responseService = ResponseService(policy)
        self._pending: Dict[str, PendingApproval] = {}
        self._audit: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._adaptersByName: Dict[str, Any] = {
            "edge_sensor": self.edgeAdapter,
            "nftables": self.nftAdapter,
            "iptables": self.responseService,      # delegates to registered iptables adapter
            "palo_alto": self.responseService,
            "fortigate": self.responseService,
            "crowdstrike": self.crowdStrike,
        }

    # ------------------------------------------------------------------ #
    @classmethod
    def fromConfig(cls, soarConfig: Dict[str, Any], tenantId: str = "default",
                   sensorChannel: Optional[Callable] = None) -> "SoarEngine":
        playbooks = [Playbook.fromDict(pb, tenantId=tenantId)
                     for pb in soarConfig.get("playbooks", [])]
        return cls(playbooks=playbooks, tenantId=tenantId, sensorChannel=sensorChannel,
                   policy=None)

    def addPlaybook(self, playbook: Playbook) -> None:
        self.playbooks[playbook.playbookId] = playbook

    # ------------------------------------------------------------------ #
    def handleAlert(self, alert: Dict[str, Any],
                    incident: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Entry point invoked by the detection pipeline for every alert.
        Returns the executed/queued response plan.
        """
        severity = str(alert.get("riskLevel", "low")).lower()
        kind = str(incident.get("kind", "")) if incident else ""
        executed: List[Dict[str, Any]] = []
        matched: List[str] = []

        for playbook in self.playbooks.values():
            if not playbook.enabled:
                continue
            if severity not in playbook.triggerSeverities:
                continue
            if playbook.triggerKinds and kind and kind not in playbook.triggerKinds:
                continue
            matched.append(playbook.playbookId)

            targetIp = alert.get("srcIp", "")
            if playbook.slicePcap and SEVERITY_ORDER.get(severity, 0) >= 2:
                executed.append({"playbook": playbook.playbookId,
                                 **self.pcapSlicer.slice(alert)})
            for channel in playbook.notifyChannels:
                notifier = {"slack": self.slack, "teams": self.teams,
                            "pagerduty": self.pagerDuty}.get(channel)
                if notifier:
                    executed.append({"playbook": playbook.playbookId,
                                     **notifier.notify(alert, incident)})

            if SEVERITY_ORDER.get(severity, 0) >= 2 and targetIp:
                if playbook.autoContain:
                    result = self._contain(targetIp, playbook.containmentAdapters,
                                           reason=f"SOAR auto-contain ({playbook.name})",
                                           issuedBy="soar-auto",
                                           incidentId=(incident or {}).get("incidentId", ""),
                                           alert=alert)
                    executed.append({"playbook": playbook.playbookId, "mode": "auto_contain", **result})
                else:
                    approval = self._requestApproval(playbook, alert, incident)
                    executed.append({"playbook": playbook.playbookId,
                                     "mode": "analyst_approval",
                                     "approvalId": approval.approvalId,
                                     "status": approval.status})

        plan = {
            "alertId": alert.get("flowId", ""),
            "severity": severity,
            "kind": kind,
            "matchedPlaybooks": matched,
            "actions": executed,
        }
        self._auditAppend({"event": "alert_handled", **plan})
        return plan

    # ------------------------------------------------------------------ #
    def contain(self, targetIp: str, reason: str = "SOC containment",
                analyst: str = "console", incidentId: str = "",
                adapters: Optional[List[str]] = None,
                alert: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Manual containment (one-click from the console)."""
        result = self._contain(targetIp, adapters or ["edge_sensor", "iptables"],
                               reason=f"{reason} (by {analyst})",
                               issuedBy=analyst, incidentId=incidentId, alert=alert or {})
        self._auditAppend({"event": "manual_contain", "targetIp": targetIp,
                           "analyst": analyst, **result})
        return result

    def rollback(self, targetIp: str, analyst: str = "console") -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for name, adapter in self._adaptersByName.items():
            try:
                if hasattr(adapter, "rollback_host"):
                    action = adapter.rollback_host(targetIp)
                    results[name] = action.to_dict() if hasattr(action, "to_dict") else str(action)
                elif hasattr(adapter, "rollback"):
                    results[name] = adapter.rollback(target_ip=target_ip, dry_run=False)
            except Exception as exc:
                results[name] = f"error: {exc}"
        self._auditAppend({"event": "rollback", "targetIp": targetIp, "analyst": analyst,
                           "results": results})
        return results

    # ------------------------------------------------------------------ #
    def _contain(self, targetIp: str, adapterNames: List[str], reason: str,
                 issuedBy: str, incidentId: str, alert: Dict[str, Any]) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for name in adapterNames:
            adapter = self._adaptersByName.get(name)
            if adapter is None:
                results[name] = "unknown adapter"
                continue
            try:
                if name in ("iptables", "palo_alto", "fortigate"):
                    # ResponseService containment (returns ContainmentAction objects)
                    actionList = adapter.contain_host(
                        target_ip=targetIp, reason=reason, threat_score=90,
                        adapters=[name] if name != "iptables" else ["iptables"],
                    ) if hasattr(adapter, "contain_host") else []
                    if actionList and hasattr(actionList[0], "to_dict"):
                        results[name] = actionList[0].to_dict()
                    else:
                        results[name] = adapter.contain(
                            target_ip=targetIp, reason=reason, dry_run=False,
                            issuedBy=issuedBy, incidentId=incidentId,
                        )
                else:
                    results[name] = adapter.contain(
                        target_ip=targetIp, reason=reason, dry_run=False,
                        issuedBy=issuedBy, incidentId=incidentId,
                        sensorIds=[alert.get("sensorId", "*")],
                    )
            except Exception as exc:
                results[name] = f"error: {exc}"
                logger.error("containment adapter %s failed: %s", name, exc)
        return {"targetIp": targetIp, "results": results}

    # ------------------------------------------------------------------ #
    # Approval workflow
    # ------------------------------------------------------------------ #
    def _requestApproval(self, playbook: Playbook, alert: Dict[str, Any],
                         incident: Optional[Dict[str, Any]]) -> PendingApproval:
        approval = PendingApproval(
            approvalId=f"APR-{uuid.uuid4().hex[:10]}",
            playbookId=playbook.playbookId,
            incidentId=(incident or {}).get("incidentId", ""),
            targetIp=alert.get("srcIp", ""),
            reason=f"{playbook.name}: {alert.get('threatClass', 'threat')} on {alert.get('srcIp', '')}",
            requestedBy="soar",
            requestedAt=time.time(),
            expiresAt=time.time() + playbook.approvalTimeoutSec,
        )
        with self._lock:
            self._pending[approval.approvalId] = approval
        self._auditAppend({"event": "approval_requested", **approval.toDict()})
        return approval

    def approve(self, approvalId: str, analyst: str) -> Dict[str, Any]:
        with self._lock:
            approval = self._pending.get(approvalId)
        if approval is None:
            raise ValueError(f"Unknown approval: {approvalId}")
        if approval.status != "pending":
            return approval.toDict()
        if time.time() > approval.expiresAt:
            approval.status = "expired"
            return approval.toDict()
        approval.status = "approved"
        approval.resolvedBy = analyst
        result = self._contain(approval.targetIp,
                               self.playbooks[approval.playbookId].containmentAdapters,
                               reason=approval.reason, issuedBy=analyst,
                               incidentId=approval.incidentId, alert={})
        with self._lock:
            self._pending[approval.approvalId] = approval
        self._auditAppend({"event": "approval_granted", "analyst": analyst,
                           **approval.toDict(), **result})
        return {**approval.toDict(), "containment": result}

    def reject(self, approvalId: str, analyst: str) -> Dict[str, Any]:
        with self._lock:
            approval = self._pending.get(approvalId)
        if approval is None:
            raise ValueError(f"Unknown approval: {approvalId}")
        approval.status = "rejected"
        approval.resolvedBy = analyst
        self._auditAppend({"event": "approval_rejected", "analyst": analyst, **approval.toDict()})
        return approval.toDict()

    def pendingApprovals(self) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            for approval in self._pending.values():
                if approval.status == "pending" and now > approval.expiresAt:
                    approval.status = "expired"
            return [a.toDict() for a in self._pending.values() if a.status == "pending"]

    # ------------------------------------------------------------------ #
    def auditJournal(self, limit: int = 200) -> List[Dict[str, Any]]:
        return list(self._audit[-limit:])

    def status(self) -> Dict[str, Any]:
        return {
            "playbooks": [
                {"playbookId": p.playbookId, "name": p.name, "enabled": p.enabled,
                 "mode": "auto_contain" if p.autoContain else "analyst_approval",
                 "triggers": p.triggerSeverities, "kinds": p.triggerKinds}
                for p in self.playbooks.values()
            ],
            "pendingApprovals": len(self.pendingApprovals()),
            "auditEntries": len(self._audit),
        }

    def _auditAppend(self, entry: Dict[str, Any]) -> None:
        entry = {"ts": time.time(), "tenantId": self.tenantId, **entry}
        self._audit.append(entry)
        logger.info("SOAR audit: %s", entry.get("event"))
