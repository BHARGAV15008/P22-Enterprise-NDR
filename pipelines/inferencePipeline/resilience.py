"""
Fail-Open Inference Resilience: Circuit Breaker, Backpressure & Fast-Path Fallback.

Ensures zero inline or monitoring bottleneck if GPU/DL inference queues exceed
the 100ms latency SLA.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass
class ResilienceConfig:
    sla_ms: float = 100.0
    failure_threshold: int = 5
    reset_timeout_sec: float = 30.0
    max_queue_depth: int = 5000
    fail_open_enabled: bool = True


class InferenceCircuitBreaker:
    """Protects inference pipeline with SLA-aware circuit breaker & heuristic fallback."""

    def __init__(self, config: Optional[ResilienceConfig] = None) -> None:
        self.config = config or ResilienceConfig()
        self.state: str = "CLOSED"  # CLOSED | OPEN | HALF_OPEN
        self.failure_count: int = 0
        self.opened_at: float = 0.0
        self.fallback_invocations: int = 0

    def _allow_primary(self, queue_depth: int) -> bool:
        if queue_depth > self.config.max_queue_depth:
            return False
        if self.state == "OPEN":
            if (time.time() - self.opened_at) >= self.config.reset_timeout_sec:
                self.state = "HALF_OPEN"
                return True
            return False
        return True

    def execute(
        self,
        primary_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        flow: Dict[str, Any],
        queue_depth: int = 0,
    ) -> Dict[str, Any]:
        if not self._allow_primary(queue_depth):
            return self._fast_path_heuristic(flow, reason="circuit_open_or_backpressure")

        t0 = time.perf_counter()
        try:
            res = primary_fn(flow)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > self.config.sla_ms:
                self._record_failure()
            else:
                self.failure_count = 0
                self.state = "CLOSED"
            res["inference_mode"] = "primary_dl"
            res["latency_ms"] = round(elapsed_ms, 3)
            return res
        except Exception:
            self._record_failure()
            if self.config.fail_open_enabled:
                return self._fast_path_heuristic(flow, reason="primary_exception")
            raise

    def _record_failure(self) -> None:
        self.failure_count += 1
        if self.failure_count >= self.config.failure_threshold:
            self.state = "OPEN"
            self.opened_at = time.time()

    def _fast_path_heuristic(self, flow: Dict[str, Any], reason: str) -> Dict[str, Any]:
        self.fallback_invocations += 1
        dst_port = int(flow.get("dst_port", 0) or 0)
        total_bytes = int(flow.get("total_bytes", 0) or 0)
        score = 0.72 if dst_port in (445, 3389, 4444) else (0.55 if total_bytes > 5_000_000 else 0.12)
        return {
            "threat_score": score,
            "threat_class": "FastPath_Suspicious" if score >= 0.5 else "Benign",
            "inference_mode": f"fail_open_heuristic:{reason}",
            "latency_ms": 0.05,
        }
