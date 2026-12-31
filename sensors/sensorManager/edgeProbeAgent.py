"""
Distributed Edge Probe Agent for Branch, DMZ, Core SPAN/TAP & Cloud VPC Mirrors.

Extracts flow/tunnel metadata locally, compresses batches, and streams over
mTLS-ready Kafka ingestion while exposing Prometheus packet-drop telemetry.
"""

from __future__ import annotations

import json
import os
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from encryptedTrafficIDS.dataLoaders.enterpriseIngestion.kafkaStreamLoader import EnterpriseIngestionService
from encryptedTrafficIDS.sensors.packetCapture.ringBufferCapture import RingBufferCaptureEngine
from encryptedTrafficIDS.sensors.tunnelParser import TunnelParser


@dataclass
class SensorHealthMetrics:
    sensor_id: str
    cpu_pct: float = 0.0
    ring_saturation_pct: float = 0.0
    drop_rate_pct: float = 0.0
    flow_cache_eviction_rate: float = 0.0
    batches_sent: int = 0
    bytes_compressed: int = 0
    mtls_enabled: bool = True

    def to_prometheus_text(self) -> str:
        lines = [
            f'p22_sensor_cpu_percent{{sensor="{self.sensor_id}"}} {self.cpu_pct}',
            f'p22_sensor_ring_saturation_percent{{sensor="{self.sensor_id}"}} {self.ring_saturation_pct}',
            f'p22_sensor_packet_drop_rate_percent{{sensor="{self.sensor_id}"}} {self.drop_rate_pct}',
            f'p22_sensor_flow_cache_eviction_rate{{sensor="{self.sensor_id}"}} {self.flow_cache_eviction_rate}',
            f'p22_sensor_batches_sent_total{{sensor="{self.sensor_id}"}} {self.batches_sent}',
        ]
        return "\n".join(lines) + "\n"


class EdgeProbeAgent:
    """Lightweight edge sensor capturing frames, stripping tunnels, and streaming batches."""

    def __init__(
        self,
        sensor_id: Optional[str] = None,
        ingestion: Optional[EnterpriseIngestionService] = None,
        mtls_enabled: bool = True,
    ) -> None:
        self.sensor_id = sensor_id or os.environ.get("SENSOR_ID", "edge-sensor-01")
        self.capture = RingBufferCaptureEngine()
        self.tunnel_parser = TunnelParser()
        self.ingestion = ingestion or EnterpriseIngestionService(use_memory_fallback=True)
        self.mtls_enabled = mtls_enabled
        self.health = SensorHealthMetrics(sensor_id=self.sensor_id, mtls_enabled=mtls_enabled)
        self._batch: List[Dict[str, Any]] = []

    def process_raw_frame(self, raw_frame: bytes, tenant_id: str = "default") -> Dict[str, Any]:
        self.capture.enqueue_frame(raw_frame)
        parsed = self.tunnel_parser.parse_frame(raw_frame)
        record = parsed.to_dict()
        record["sensor_id"] = self.sensor_id
        record["tenant_id"] = tenant_id
        record["timestamp"] = time.time()
        self._batch.append(record)
        return record

    def flush_compressed_batch(self) -> bytes:
        if not self._batch:
            return b""
        payload = json.dumps({"sensor_id": self.sensor_id, "mtls": self.mtls_enabled, "flows": self._batch}).encode("utf-8")
        compressed = zlib.compress(payload, level=6)
        self.ingestion.ingest_flows(self._batch)
        self.health.batches_sent += 1
        self.health.bytes_compressed += len(compressed)
        stats = self.capture.get_stats()
        self.health.ring_saturation_pct = stats["ring_saturation_pct"]
        self.health.drop_rate_pct = stats["drop_rate_pct"]
        self._batch.clear()
        return compressed
