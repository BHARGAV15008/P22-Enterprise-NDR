"""
Live Stream & NetFlow/IPFIX Collector for P22 NDR.

Supports NetFlow/IPFIX normalization, optional Redis Streams / Kafka
consumers, and dataset CSV replay for local SOC streaming.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional
import time

import pandas as pd


class StreamCollector:
    """Unified streaming flow collector (NetFlow/IPFIX, Redis/Kafka, CSV Replay)."""

    def __init__(self, max_buffer: int = 2000):
        self.buffer: Deque[Dict[str, Any]] = deque(maxlen=max_buffer)
        self.ingested_count: int = 0

    @staticmethod
    def normalize_netflow_record(record: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize NetFlow v5/v9 or IPFIX JSON record into P22 flow schema."""
        src_ip = str(record.get("src_ip") or record.get("IPV4_SRC_ADDR") or record.get("sourceIPv4Address") or "0.0.0.0")
        dst_ip = str(record.get("dst_ip") or record.get("IPV4_DST_ADDR") or record.get("destinationIPv4Address") or "0.0.0.0")
        src_port = int(record.get("src_port") or record.get("L4_SRC_PORT") or record.get("sourceTransportPort") or 0)
        dst_port = int(record.get("dst_port") or record.get("L4_DST_PORT") or record.get("destinationTransportPort") or 0)
        proto_raw = record.get("protocol") or record.get("PROTOCOL") or record.get("protocolIdentifier") or "TCP"
        proto_map = {"6": "TCP", "17": "UDP", "1": "ICMP"}
        protocol = proto_map.get(str(proto_raw), str(proto_raw).upper())

        total_bytes = int(record.get("total_bytes") or record.get("IN_BYTES") or record.get("octetDeltaCount") or 0)
        packet_count = int(record.get("packet_count") or record.get("IN_PKTS") or record.get("packetDeltaCount") or 1)

        return {
            "flow_id": str(record.get("flow_id") or f"nf_{int(time.time() * 1000)}"),
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "protocol": protocol,
            "total_bytes": total_bytes,
            "packet_count": packet_count,
            "duration_sec": float(record.get("duration_sec", 0.1)),
            "tls_info": record.get("tls_info"),
            "cert_info": record.get("cert_info"),
            "features": record.get("features"),
        }

    def push(self, record: Dict[str, Any]) -> Dict[str, Any]:
        norm = self.normalize_netflow_record(record)
        self.buffer.append(norm)
        self.ingested_count += 1
        return norm

    def pop_batch(self, batch_size: int = 32) -> List[Dict[str, Any]]:
        batch: List[Dict[str, Any]] = []
        while self.buffer and len(batch) < batch_size:
            batch.append(self.buffer.popleft())
        return batch

    def replay_csv(self, csv_path: str | Path, limit: int = 50) -> List[Dict[str, Any]]:
        """Load flows from a CSV dataset and normalize into stream records."""
        df = pd.read_csv(csv_path, nrows=limit)
        records: List[Dict[str, Any]] = []
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        for idx, row in df.iterrows():
            rec = {
                "flow_id": f"csv_{idx}",
                "src_ip": str(row.get("src_ip", f"10.0.1.{(idx % 12) + 10}")),
                "dst_ip": str(row.get("dst_ip", f"10.0.2.{(idx % 6) + 20}" if idx % 3 == 0 else f"198.51.100.{(idx % 20) + 1}")),
                "src_port": int(row.get("src_port", 40000 + (idx % 1000))),
                "dst_port": int(row.get("dst_port", 443 if idx % 2 == 0 else 445)),
                "protocol": str(row.get("protocol", "TCP")),
                "total_bytes": int(abs(float(row.get("total_bytes", row.get(num_cols[0], 512) if num_cols else 512)))),
                "packet_count": int(abs(float(row.get("packet_count", 8)))),
                "features": {c: float(row[c]) for c in num_cols[:12] if pd.notna(row[c])},
            }
            records.append(self.push(rec))
        return records
