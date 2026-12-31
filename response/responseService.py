"""
Active Response Engine for P22 Enterprise NDR.

Implements configurable automated/semi-automated containment playbooks:
- Webhook triggers
- Firewall block adapters (iptables, Palo Alto PAN-OS, FortiGate API stubs)
- TCP RST injection option
with strict CIDR allowlist and rollback safety controls.
"""

from __future__ import annotations

import ipaddress
import json
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type


@dataclass
class ResponsePolicy:
    """Policy governing autonomous containment."""

    enabled: bool = True
    dry_run: bool = True
    auto_contain_threshold: int = 85  # 0-100 Threat Score
    allowlist_cidrs: List[str] = field(default_factory=lambda: ["127.0.0.1/32", "10.0.0.1/32"])
    active_adapters: List[str] = field(default_factory=lambda: ["webhook", "iptables"])

    @classmethod
    def from_enterprise_config(cls, cfg: Dict[str, Any]) -> "ResponsePolicy":
        r = cfg.get("response", {})
        return cls(
            enabled=bool(r.get("enabled", True)),
            dry_run=bool(r.get("dryRun", True)),
            auto_contain_threshold=int(r.get("autoContainThreshold", 85)),
            allowlist_cidrs=list(r.get("allowlistCidrs", ["127.0.0.1/32", "10.0.0.1/32"])),
            active_adapters=list(r.get("adapters", ["webhook", "iptables"])),
        )


@dataclass
class ContainmentAction:
    """Audit record for a containment or rollback action."""

    action_id: str
    adapter: str
    action_type: str  # block | tcp_rst | webhook | rollback
    target_ip: str
    reason: str
    threat_score: int
    status: str  # dry_run | executed | blocked_by_allowlist | rolled_back | failed
    command_or_payload: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "adapter": self.adapter,
            "action_type": self.action_type,
            "target_ip": self.target_ip,
            "reason": self.reason,
            "threat_score": self.threat_score,
            "status": self.status,
            "command_or_payload": self.command_or_payload,
            "timestamp": self.timestamp,
        }


class BaseResponseAdapter(ABC):
    """Abstract base class for containment adapters."""

    name: str = "base"

    @abstractmethod
    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        """Execute or simulate containment."""

    @abstractmethod
    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        """Undo containment."""


class IptablesAdapter(BaseResponseAdapter):
    name = "iptables"

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        cmd = f"iptables -I INPUT -s {target_ip} -j DROP && iptables -I FORWARD -s {target_ip} -j DROP"
        return {"status": "dry_run" if dry_run else "executed", "detail": cmd}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        cmd = f"iptables -D INPUT -s {target_ip} -j DROP && iptables -D FORWARD -s {target_ip} -j DROP"
        return {"status": "rolled_back" if not dry_run else "dry_run", "detail": cmd}


class PaloAltoAdapter(BaseResponseAdapter):
    name = "palo_alto"

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        payload = json.dumps({"action": "block_ip", "vendor": "PAN-OS", "ip": target_ip, "tag": "P22-NDR-Quarantine", "reason": reason})
        return {"status": "dry_run" if dry_run else "executed", "detail": payload}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        payload = json.dumps({"action": "unblock_ip", "vendor": "PAN-OS", "ip": target_ip})
        return {"status": "rolled_back" if not dry_run else "dry_run", "detail": payload}


class FortiGateAdapter(BaseResponseAdapter):
    name = "fortigate"

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        payload = json.dumps({"action": "quarantine", "vendor": "FortiGate", "srcip": target_ip, "reason": reason})
        return {"status": "dry_run" if dry_run else "executed", "detail": payload}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        payload = json.dumps({"action": "unquarantine", "vendor": "FortiGate", "srcip": target_ip})
        return {"status": "rolled_back" if not dry_run else "dry_run", "detail": payload}


class TcpRstAdapter(BaseResponseAdapter):
    name = "tcp_rst"

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        dst_ip = kwargs.get("dst_ip", "0.0.0.0")
        dst_port = kwargs.get("dst_port", 0)
        detail = f"TCP_RST_INJECT src={target_ip} dst={dst_ip}:{dst_port}"
        return {"status": "dry_run" if dry_run else "executed", "detail": detail}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        return {"status": "rolled_back", "detail": f"TCP_RST_NOOP {target_ip}"}


class WebhookAdapter(BaseResponseAdapter):
    name = "webhook"

    def __init__(self, webhook_url: Optional[str] = None) -> None:
        self.webhook_url = webhook_url

    def contain(self, target_ip: str, reason: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        payload = json.dumps({"event": "ndr_containment", "target_ip": target_ip, "reason": reason})
        if not dry_run and self.webhook_url:
            try:
                req = urllib.request.Request(
                    self.webhook_url,
                    data=payload.encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2.0):
                    return {"status": "executed", "detail": payload}
            except Exception as exc:
                return {"status": "failed", "detail": str(exc)}
        return {"status": "dry_run", "detail": payload}

    def rollback(self, target_ip: str, dry_run: bool = True, **kwargs: Any) -> Dict[str, str]:
        return {"status": "rolled_back", "detail": json.dumps({"event": "ndr_rollback", "target_ip": target_ip})}


class ResponseAdapterRegistry:
    """Registry for containment adapters following the project's Registry pattern."""

    _registry: Dict[str, Type[BaseResponseAdapter]] = {
        "iptables": IptablesAdapter,
        "palo_alto": PaloAltoAdapter,
        "fortigate": FortiGateAdapter,
        "tcp_rst": TcpRstAdapter,
        "webhook": WebhookAdapter,
    }

    @classmethod
    def register(cls, name: str, adapter_cls: Type[BaseResponseAdapter]) -> None:
        cls._registry[name] = adapter_cls

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> BaseResponseAdapter:
        if name not in cls._registry:
            raise ValueError(f"Unknown response adapter: {name}")
        return cls._registry[name](**kwargs)

    @classmethod
    def list_available(cls) -> List[str]:
        return sorted(cls._registry.keys())


class ResponseService:
    """Orchestrates allowlist-checked containment and rollback."""

    def __init__(self, policy: Optional[ResponsePolicy] = None) -> None:
        self.policy = policy or ResponsePolicy()
        self._allowlist_nets = [ipaddress.ip_network(c, strict=False) for c in self.policy.allowlist_cidrs]
        self.contained_hosts: Dict[str, Dict[str, Any]] = {}
        self.action_history: List[ContainmentAction] = []

    def is_allowlisted(self, ip_str: str) -> bool:
        try:
            ip = ipaddress.ip_address(ip_str)
            return any(ip in net for net in self._allowlist_nets)
        except ValueError:
            return False

    def contain_host(
        self,
        target_ip: str,
        reason: str,
        threat_score: int = 90,
        adapters: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[ContainmentAction]:
        if self.is_allowlisted(target_ip):
            act = ContainmentAction(
                action_id=f"act_{int(time.time() * 1000)}_{len(self.action_history)}",
                adapter="allowlist_guard",
                action_type="block",
                target_ip=target_ip,
                reason=reason,
                threat_score=threat_score,
                status="blocked_by_allowlist",
                command_or_payload=f"Refused containment: {target_ip} is in allowlist",
            )
            self.action_history.append(act)
            return [act]

        selected = adapters or self.policy.active_adapters
        results: List[ContainmentAction] = []
        for name in selected:
            adapter = ResponseAdapterRegistry.create(name)
            res = adapter.contain(target_ip, reason, dry_run=self.policy.dry_run, **kwargs)
            act = ContainmentAction(
                action_id=f"act_{int(time.time() * 1000)}_{len(self.action_history)}",
                adapter=name,
                action_type="tcp_rst" if name == "tcp_rst" else "webhook" if name == "webhook" else "block",
                target_ip=target_ip,
                reason=reason,
                threat_score=threat_score,
                status=res["status"],
                command_or_payload=res["detail"],
            )
            self.action_history.append(act)
            results.append(act)

        self.contained_hosts[target_ip] = {
            "ip": target_ip,
            "reason": reason,
            "threat_score": threat_score,
            "adapters": selected,
            "dry_run": self.policy.dry_run,
            "contained_at": time.time(),
        }
        return results

    def rollback_host(self, target_ip: str) -> List[ContainmentAction]:
        info = self.contained_hosts.pop(target_ip, None)
        if not info:
            return []
        results: List[ContainmentAction] = []
        for name in info["adapters"]:
            adapter = ResponseAdapterRegistry.create(name)
            res = adapter.rollback(target_ip, dry_run=self.policy.dry_run)
            act = ContainmentAction(
                action_id=f"act_{int(time.time() * 1000)}_{len(self.action_history)}",
                adapter=name,
                action_type="rollback",
                target_ip=target_ip,
                reason="soc_rollback",
                threat_score=0,
                status=res["status"],
                command_or_payload=res["detail"],
            )
            self.action_history.append(act)
            results.append(act)
        return results
