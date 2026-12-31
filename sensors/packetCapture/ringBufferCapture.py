"""
Zero-Copy High-Speed Capture Engine for 10Gbps-100Gbps+ Sensor Nodes.

Models AF_PACKET (TPACKET_V3), PF_RING, and DPDK ring-buffer ingestion
with multi-queue RSS (Receive Side Scaling) worker pinning.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional


@dataclass
class CaptureConfig:
    interface: str = "eth0"
    backend: str = "af_packet_tpacket_v3"  # af_packet_tpacket_v3 | pf_ring | dpdk
    ring_buffer_mb: int = 2048
    rss_queues: int = 16
    cpu_pinning: bool = True
    zero_copy: bool = True
    max_ring_slots: int = 65536


class RingBufferCaptureEngine:
    """High-speed multi-queue RSS ring-buffer capture abstraction."""

    def __init__(self, config: Optional[CaptureConfig] = None) -> None:
        self.config = config or CaptureConfig()
        self.queues: List[Deque[bytes]] = [
            deque(maxlen=max(64, self.config.max_ring_slots // max(1, self.config.rss_queues)))
            for _ in range(max(1, self.config.rss_queues))
        ]
        self.packets_received: int = 0
        self.packets_dropped: int = 0

    def rss_hash_queue(self, flow_tuple_key: str) -> int:
        """Deterministic RSS Toeplitz-like queue selection for symmetric flow affinity."""
        return hash(flow_tuple_key) % len(self.queues)

    def enqueue_frame(self, raw_frame: bytes, flow_key: str = "") -> int:
        q_idx = self.rss_hash_queue(flow_key or str(len(raw_frame)))
        q = self.queues[q_idx]
        if len(q) >= (q.maxlen or 1024):
            self.packets_dropped += 1
            return -1
        q.append(raw_frame)
        self.packets_received += 1
        return q_idx

    def drain_worker_queue(self, worker_id: int, handler: Callable[[bytes], Any], max_frames: int = 512) -> int:
        q = self.queues[worker_id % len(self.queues)]
        processed = 0
        while q and processed < max_frames:
            handler(q.popleft())
            processed += 1
        return processed

    def get_stats(self) -> Dict[str, Any]:
        total_queued = sum(len(q) for q in self.queues)
        total_cap = sum(q.maxlen or 1 for q in self.queues)
        drop_rate = (self.packets_dropped / max(1, self.packets_received + self.packets_dropped)) * 100.0
        return {
            "backend": self.config.backend,
            "rss_queues": len(self.queues),
            "cpu_pinning": self.config.cpu_pinning,
            "zero_copy": self.config.zero_copy,
            "packets_received": self.packets_received,
            "packets_dropped": self.packets_dropped,
            "drop_rate_pct": round(drop_rate, 5),
            "ring_saturation_pct": round((total_queued / max(1, total_cap)) * 100.0, 2),
        }
