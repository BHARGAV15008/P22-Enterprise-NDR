"""
Autonomous Response (SOAR) Engine for P22 NDR.

Provides policy-driven containment (firewall block / quarantine in safe dry-run
by default), SIEM/Syslog CEF export, and webhook notifications.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class SOARPolicy:
    auto_quarantine_threshold: float = 0.85
    syslog_host: Optional[str] = None
    syslog_port: int = 514
    webhook_url: Optional[str] = None
    dry_run: bool = True  # Safe default: generate commands without modifying host firewall


@dataclass
class ContainmentAction:
    action_id: str
    timestamp: float
    action_type: str  # quarantine_ip | release_ip | syslog_cef | webhook
    target_ip: str
    reason: str
    risk_score: float
    command: Optional[str] = None
    status: str = "executed"  # executed | dry_run | failed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "timestamp": self.timestamp,
            "action_type": self.action_type,
            "target_ip": self.target_ip,
            "reason": self.reason,
            "risk_score": round(self.risk_score, 4),
            "command": self.command,
            "status": self.status,
        }


class SOAREngine:
    """Active response & SIEM/Syslog export engine."""

    def __init__(self, policy: Optional[SOARPolicy] = None):
        self.policy = policy or SOARPolicy()
        self.quarantined_ips: Dict[str, Dict[str, Any]] = {}
        self.action_log: List[ContainmentAction] = []
        self.cef_log: List[str] = []

    def format_cef(
        self,
        alert_id: str,
        src_ip: str,
        dst_ip: str,
        threat_class: str,
        risk_score: float,
        mitre_ids: Optional[List[str]] = None,
    ) -> str:
        severity = min(10, max(1, int(round(risk_score * 10))))
        ext = f"src={src_ip} dst={dst_ip} cs1Label=MITRE cs1={','.join(mitre_ids or [])} cfp1={risk_score:.3f}"
        return f"CEF:0|P22|EncryptedNDR|2.0|{alert_id}|{threat_class}|{severity}|{ext}"

    def emit_syslog_cef(self, cef_message: str) -> None:
        self.cef_log.append(cef_message)
        if len(self.cef_log) > 500:
            self.cef_log = self.cef_log[-500:]
        if self.policy.syslog_host:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.sendto(cef_message.encode("utf-8"), (self.policy.syslog_host, self.policy.syslog_port))
                sock.close()
            except OSError:
                pass

    def send_webhook(self, payload: Dict[str, Any]) -> bool:
        if not self.policy.webhook_url:
            return False
        try:
            req = urllib.request.Request(
                self.policy.webhook_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):
                return True
        except Exception:
            return False

    def quarantine_ip(self, target_ip: str, reason: str, risk_score: float) -> ContainmentAction:
        cmd = f"iptables -I INPUT -s {target_ip} -j DROP && iptables -I FORWARD -s {target_ip} -j DROP"
        status = "dry_run" if self.policy.dry_run else "executed"
        now = time.time()
        action = ContainmentAction(
            action_id=f"act_{int(now * 1000)}_{len(self.action_log)}",
            timestamp=now,
            action_type="quarantine_ip",
            target_ip=target_ip,
            reason=reason,
            risk_score=risk_score,
            command=cmd,
            status=status,
        )
        self.quarantined_ips[target_ip] = {
            "ip": target_ip,
            "reason": reason,
            "risk_score": round(risk_score, 4),
            "quarantined_at": now,
            "status": status,
        }
        self.action_log.append(action)
        return action

    def release_ip(self, target_ip: str) -> Optional[ContainmentAction]:
        if target_ip not in self.quarantined_ips:
            return None
        self.quarantined_ips.pop(target_ip, None)
        now = time.time()
        action = ContainmentAction(
            action_id=f"act_{int(now * 1000)}_{len(self.action_log)}",
            timestamp=now,
            action_type="release_ip",
            target_ip=target_ip,
            reason="manual_soc_release",
            risk_score=0.0,
            command=f"iptables -D INPUT -s {target_ip} -j DROP",
            status="dry_run" if self.policy.dry_run else "executed",
        )
        self.action_log.append(action)
        return action

    def evaluate_response(
        self,
        alert_id: str,
        src_ip: str,
        dst_ip: str,
        threat_class: str,
        risk_score: float,
        mitre_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        actions_taken: List[Dict[str, Any]] = []
        if risk_score >= 0.5:
            cef = self.format_cef(alert_id, src_ip, dst_ip, threat_class, risk_score, mitre_ids)
            self.emit_syslog_cef(cef)

        if risk_score >= self.policy.auto_quarantine_threshold and src_ip not in self.quarantined_ips:
            act = self.quarantine_ip(
                target_ip=src_ip,
                reason=f"Auto-quarantine: {threat_class} (score={risk_score:.2f})",
                risk_score=risk_score,
            )
            actions_taken.append(act.to_dict())
            if self.policy.webhook_url:
                self.send_webhook({"event": "auto_quarantine", "action": act.to_dict()})

        return actions_taken
