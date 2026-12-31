"""
Immutable Hash-Chained Audit Logger for SOC2, ISO 27001, PCI-DSS & HIPAA.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AuditEvent:
    seq: int
    timestamp: float
    actor: str
    tenant_id: str
    action: str
    resource: str
    details: Dict[str, Any]
    prev_hash: str
    event_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "tenant_id": self.tenant_id,
            "action": self.action,
            "resource": self.resource,
            "details": self.details,
            "prev_hash": self.prev_hash,
            "event_hash": self.event_hash,
        }


class ImmutableAuditLogger:
    """Append-only SHA-256 hash-chained audit trail with tamper verification."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self.log_path = log_path
        self.events: List[AuditEvent] = []
        self._last_hash: str = "0" * 64

    def record(
        self,
        actor: str,
        action: str,
        resource: str,
        details: Optional[Dict[str, Any]] = None,
        tenant_id: str = "default",
    ) -> AuditEvent:
        seq = len(self.events) + 1
        ts = time.time()
        payload = {
            "seq": seq,
            "timestamp": ts,
            "actor": actor,
            "tenant_id": tenant_id,
            "action": action,
            "resource": resource,
            "details": details or {},
            "prev_hash": self._last_hash,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        ev = AuditEvent(**payload, event_hash=digest)
        self.events.append(ev)
        self._last_hash = digest

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(ev.to_dict()) + "\n")
        return ev

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for ev in self.events:
            if ev.prev_hash != prev:
                return False
            payload = {
                "seq": ev.seq,
                "timestamp": ev.timestamp,
                "actor": ev.actor,
                "tenant_id": ev.tenant_id,
                "action": ev.action,
                "resource": ev.resource,
                "details": ev.details,
                "prev_hash": ev.prev_hash,
            }
            expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
            if expected != ev.event_hash:
                return False
            prev = ev.event_hash
        return True
