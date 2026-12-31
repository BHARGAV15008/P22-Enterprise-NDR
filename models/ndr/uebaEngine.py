"""
User & Entity Behavior Analytics (UEBA) Engine for P22 NDR.

Learns per-entity (IP/Host) normal behavioral baselines online using Welford's
running mean/variance and tracks unseen destinations, ports, and JA4 fingerprints
to detect zero-day and insider threats without labeled signatures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class RunningStat:
    """Welford online mean & variance estimator."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / (self.count - 1)))

    def z_score(self, value: float) -> float:
        s = self.std
        if s < 1e-6:
            return 0.0
        return abs(value - self.mean) / s


@dataclass
class UEBABaseline:
    """Behavioral baseline for a single entity (IP/host)."""

    entity_id: str
    bytes_stat: RunningStat = field(default_factory=RunningStat)
    packets_stat: RunningStat = field(default_factory=RunningStat)
    duration_stat: RunningStat = field(default_factory=RunningStat)
    known_dst_ports: Set[int] = field(default_factory=set)
    known_dst_ips: Set[str] = field(default_factory=set)
    known_ja4: Set[str] = field(default_factory=set)
    active_hours: Set[int] = field(default_factory=set)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "flow_count": self.bytes_stat.count,
            "avg_bytes": round(self.bytes_stat.mean, 2),
            "avg_packets": round(self.packets_stat.mean, 2),
            "known_ports_count": len(self.known_dst_ports),
            "known_peers_count": len(self.known_dst_ips),
            "known_ja4_count": len(self.known_ja4),
        }


@dataclass
class UEBAAnomalyResult:
    """UEBA evaluation output for a single flow."""

    entity_id: str
    ueba_score: float
    is_anomalous: bool
    baseline_mature: bool
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "ueba_score": round(self.ueba_score, 4),
            "is_anomalous": self.is_anomalous,
            "baseline_mature": self.baseline_mature,
            "reasons": self.reasons,
        }


class UEBAEngine:
    """Per-entity behavioral baselining and zero-day anomaly detector."""

    def __init__(self, min_baseline_flows: int = 10, anomaly_threshold: float = 0.55):
        self.min_baseline_flows = min_baseline_flows
        self.anomaly_threshold = anomaly_threshold
        self.baselines: Dict[str, UEBABaseline] = {}

    def get_or_create(self, entity_id: str) -> UEBABaseline:
        if entity_id not in self.baselines:
            self.baselines[entity_id] = UEBABaseline(entity_id=entity_id)
        return self.baselines[entity_id]

    def evaluate_and_update(
        self,
        entity_id: str,
        total_bytes: float,
        packet_count: int,
        duration_sec: float = 0.0,
        dst_ip: Optional[str] = None,
        dst_port: Optional[int] = None,
        ja4: Optional[str] = None,
        hour_of_day: Optional[int] = None,
        update_baseline: bool = True,
    ) -> UEBAAnomalyResult:
        baseline = self.get_or_create(entity_id)
        mature = baseline.bytes_stat.count >= self.min_baseline_flows
        reasons: List[str] = []
        score = 0.0

        if mature:
            z_bytes = baseline.bytes_stat.z_score(total_bytes)
            if z_bytes > 3.0:
                reasons.append(f"bytes_volume_spike(z={z_bytes:.1f})")
                score += min(0.45, 0.15 * (z_bytes - 2.0))

            z_pkts = baseline.packets_stat.z_score(float(packet_count))
            if z_pkts > 3.0:
                reasons.append(f"packet_rate_spike(z={z_pkts:.1f})")
                score += min(0.30, 0.10 * (z_pkts - 2.0))

            if dst_port is not None and dst_port not in baseline.known_dst_ports:
                reasons.append(f"unseen_dst_port:{dst_port}")
                score += 0.20

            if dst_ip is not None and dst_ip not in baseline.known_dst_ips:
                reasons.append(f"unseen_dst_ip:{dst_ip}")
                score += 0.15

            if ja4 is not None and baseline.known_ja4 and ja4 not in baseline.known_ja4:
                reasons.append(f"unseen_ja4_fingerprint:{ja4}")
                score += 0.25

            if hour_of_day is not None and baseline.active_hours and hour_of_day not in baseline.active_hours:
                reasons.append(f"off_hours_activity:{hour_of_day:02d}h")
                score += 0.20

        score = min(1.0, score)
        is_anomalous = mature and score >= self.anomaly_threshold

        # Only learn normal baseline if not strongly anomalous (prevents baseline poisoning)
        if update_baseline and not is_anomalous:
            baseline.bytes_stat.update(float(total_bytes))
            baseline.packets_stat.update(float(packet_count))
            baseline.duration_stat.update(float(duration_sec))
            if dst_port is not None:
                baseline.known_dst_ports.add(int(dst_port))
            if dst_ip is not None:
                baseline.known_dst_ips.add(str(dst_ip))
            if ja4 is not None:
                baseline.known_ja4.add(str(ja4))
            if hour_of_day is not None:
                baseline.active_hours.add(int(hour_of_day) % 24)

        return UEBAAnomalyResult(
            entity_id=entity_id,
            ueba_score=score,
            is_anomalous=is_anomalous,
            baseline_mature=mature,
            reasons=reasons,
        )

    def get_entity_summaries(self, limit: int = 100) -> List[Dict[str, Any]]:
        items = [b.to_dict() for b in self.baselines.values()]
        items.sort(key=lambda x: x["flow_count"], reverse=True)
        return items[:limit]
