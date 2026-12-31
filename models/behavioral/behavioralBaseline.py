"""
Self-Learning Behavioral Baseline Engine for P22 Enterprise NDR.

Learns per-host & per-subnet behavioral baselines over rolling time windows
(1h, 24h, 7d) using Isolation Forest + statistical Z-scores + C2 beaconing
periodicity analysis to detect zero-day threats and data exfiltration.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest


WINDOW_SECONDS = {
    "1h": 3600.0,
    "24h": 86400.0,
    "7d": 604800.0,
}


@dataclass
class RollingWindowStats:
    """Maintains timestamped flow samples within a rolling time window."""

    window_name: str
    window_sec: float
    events: Deque[Tuple[float, float, float, float]] = field(default_factory=deque)  # (ts, bytes, pkts, dur)
    peer_timestamps: Dict[str, Deque[float]] = field(default_factory=dict)

    def _evict_expired(self, now_ts: float) -> None:
        cutoff = now_ts - self.window_sec
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def add(self, ts: float, total_bytes: float, packet_count: float, duration_sec: float, dst_ip: str) -> None:
        self._evict_expired(ts)
        self.events.append((ts, total_bytes, packet_count, duration_sec))
        q = self.peer_timestamps.setdefault(dst_ip, deque(maxlen=64))
        q.append(ts)

    def summary(self, now_ts: float) -> Dict[str, float]:
        self._evict_expired(now_ts)
        if not self.events:
            return {"count": 0, "mean_bytes": 0.0, "std_bytes": 0.0}
        arr = np.array([e[1] for e in self.events], dtype=np.float64)
        return {
            "count": float(len(arr)),
            "mean_bytes": float(np.mean(arr)),
            "std_bytes": float(np.std(arr)),
        }

    def beacon_periodicity(self, dst_ip: str) -> float:
        """Return periodicity score [0, 1] for inter-arrival times to dst_ip (1.0 = exact beacon)."""
        ts_list = self.peer_timestamps.get(dst_ip)
        if not ts_list or len(ts_list) < 5:
            return 0.0
        diffs = np.diff(np.array(ts_list, dtype=np.float64))
        mean_diff = float(np.mean(diffs))
        if mean_diff <= 0.1:
            return 0.0
        cv = float(np.std(diffs)) / mean_diff  # coefficient of variation
        return max(0.0, min(1.0, 1.0 - cv))


@dataclass
class BehavioralAnomaly:
    """Output of the unsupervised behavioral baseline evaluation."""

    entity_id: str
    anomaly_score: float  # 0.0 - 1.0
    is_anomalous: bool
    baseline_ready: bool
    beacon_score: float
    isolation_forest_score: float
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "anomaly_score": round(self.anomaly_score, 4),
            "is_anomalous": self.is_anomalous,
            "baseline_ready": self.baseline_ready,
            "beacon_score": round(self.beacon_score, 4),
            "isolation_forest_score": round(self.isolation_forest_score, 4),
            "reasons": self.reasons,
        }


class BehavioralBaselineEngine:
    """Multi-window unsupervised behavioral AI engine (Isolation Forest + Z-score + Beaconing)."""

    def __init__(
        self,
        windows: Optional[List[str]] = None,
        min_flows_for_baseline: int = 15,
        contamination: float = 0.05,
        z_threshold: float = 3.0,
        beacon_threshold: float = 0.85,
        anomaly_threshold: float = 0.60,
    ) -> None:
        self.window_names = windows or ["1h", "24h", "7d"]
        self.min_flows_for_baseline = min_flows_for_baseline
        self.contamination = contamination
        self.z_threshold = z_threshold
        self.beacon_threshold = beacon_threshold
        self.anomaly_threshold = anomaly_threshold

        self._host_windows: Dict[str, Dict[str, RollingWindowStats]] = {}
        self._iforest_models: Dict[str, IsolationForest] = {}
        self._iforest_buffers: Dict[str, List[List[float]]] = {}

    def _get_windows(self, entity_id: str) -> Dict[str, RollingWindowStats]:
        if entity_id not in self._host_windows:
            self._host_windows[entity_id] = {
                w: RollingWindowStats(w, WINDOW_SECONDS.get(w, 3600.0))
                for w in self.window_names
            }
        return self._host_windows[entity_id]

    def evaluate_flow(self, flow: Dict[str, Any], update_baseline: bool = True) -> BehavioralAnomaly:
        entity_id = str(flow.get("src_ip", "0.0.0.0"))
        dst_ip = str(flow.get("dst_ip", "0.0.0.0"))
        ts = float(flow.get("timestamp") or time.time())
        total_bytes = float(flow.get("total_bytes", 0.0) or 0.0)
        packet_count = float(flow.get("packet_count", 1.0) or 1.0)
        duration_sec = float(flow.get("duration_sec", 0.1) or 0.1)
        dst_port = float(flow.get("dst_port", 0.0) or 0.0)

        windows = self._get_windows(entity_id)
        primary_win = windows.get("1h") or next(iter(windows.values()))
        stats = primary_win.summary(ts)
        baseline_ready = stats["count"] >= self.min_flows_for_baseline

        reasons: List[str] = []
        score = 0.0
        iforest_score = 0.0
        beacon_score = primary_win.beacon_periodicity(dst_ip)

        if baseline_ready:
            # 1. Rolling-window Z-score exfiltration check
            if stats["std_bytes"] > 1e-6:
                z = abs(total_bytes - stats["mean_bytes"]) / stats["std_bytes"]
                if z > self.z_threshold:
                    reasons.append(f"exfiltration_volume_spike(z={z:.1f})")
                    score = max(score, min(1.0, 0.45 + 0.1 * (z - self.z_threshold)))

            # 2. Unsupervised IsolationForest score
            vec = np.array([[math.log1p(total_bytes), math.log1p(packet_count), duration_sec, dst_port]], dtype=np.float32)
            model = self._iforest_models.get(entity_id)
            if model is not None:
                raw_decision = float(model.decision_function(vec)[0])
                iforest_score = max(0.0, min(1.0, 0.5 - raw_decision))
                if model.predict(vec)[0] == -1 and iforest_score >= 0.55:
                    reasons.append(f"isolation_forest_outlier({iforest_score:.2f})")
                    score = max(score, iforest_score)

            # 3. C2 Beaconing periodicity check
            if beacon_score >= self.beacon_threshold:
                reasons.append(f"c2_beaconing_periodicity({beacon_score:.2f})")
                score = max(score, beacon_score * 0.9)

        is_anomalous = baseline_ready and score >= self.anomaly_threshold

        if update_baseline and not is_anomalous:
            for win in windows.values():
                win.add(ts, total_bytes, packet_count, duration_sec, dst_ip)
            buf = self._iforest_buffers.setdefault(entity_id, [])
            buf.append([math.log1p(total_bytes), math.log1p(packet_count), duration_sec, dst_port])
            if len(buf) >= self.min_flows_for_baseline and (len(buf) == self.min_flows_for_baseline or len(buf) % 25 == 0):
                clf = IsolationForest(
                    contamination=self.contamination,
                    n_estimators=50,
                    random_state=42,
                )
                clf.fit(np.array(buf[-500:], dtype=np.float32))
                self._iforest_models[entity_id] = clf

        return BehavioralAnomaly(
            entity_id=entity_id,
            anomaly_score=score,
            is_anomalous=is_anomalous,
            baseline_ready=baseline_ready,
            beacon_score=beacon_score,
            isolation_forest_score=iforest_score,
            reasons=reasons,
        )
