"""
Enterprise Alert Manager: Deduplication, Maintenance Windows & Escalation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class EscalationTarget:
    channel: str  # slack | pagerduty | teams | webhook
    endpoint: str
    min_severity: str = "high"


class EnterpriseAlertManager:
    """Deduplicates alerts, honors maintenance windows, and routes escalations."""

    SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}

    def __init__(self, dedup_window_sec: float = 300.0) -> None:
        self.dedup_window_sec = dedup_window_sec
        self._seen_fingerprints: Dict[str, float] = {}
        self.maintenance_hosts: Set[str] = set()
        self.targets: List[EscalationTarget] = []
        self.dispatched_log: List[Dict[str, Any]] = []

    def add_maintenance_host(self, host: str) -> None:
        self.maintenance_hosts.add(host)

    def add_escalation_target(self, channel: str, endpoint: str, min_severity: str = "high") -> None:
        self.targets.append(EscalationTarget(channel=channel, endpoint=endpoint, min_severity=min_severity))

    def process_alert(self, fingerprint: str, host: str, severity: str, title: str, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now = now_ts or time.time()
        if host in self.maintenance_hosts:
            return {"status": "suppressed_maintenance", "fingerprint": fingerprint}

        last_seen = self._seen_fingerprints.get(fingerprint)
        if last_seen is not None and (now - last_seen) < self.dedup_window_sec:
            return {"status": "deduplicated", "fingerprint": fingerprint}

        self._seen_fingerprints[fingerprint] = now
        sev_rank = self.SEVERITY_RANK.get(severity.lower(), 1)
        routed_channels: List[str] = []
        for t in self.targets:
            if sev_rank >= self.SEVERITY_RANK.get(t.min_severity.lower(), 3):
                routed_channels.append(t.channel)
                self.dispatched_log.append({
                    "channel": t.channel,
                    "endpoint": t.endpoint,
                    "host": host,
                    "severity": severity,
                    "title": title,
                    "timestamp": now,
                })
        return {"status": "dispatched", "fingerprint": fingerprint, "channels": routed_channels}
