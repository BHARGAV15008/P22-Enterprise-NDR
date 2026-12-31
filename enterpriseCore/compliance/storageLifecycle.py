"""
Tiered Storage Lifecycle Manager & GDPR/PII IP Anonymizer.

Hot (Redis/OpenSearch: 7d) -> Warm (Parquet/ClickHouse: 90d) -> Cold (S3/MinIO: 365d).
"""

from __future__ import annotations

import hashlib
import time
from enum import Enum
from typing import Any, Dict


class StorageTier(str, Enum):
    HOT = "hot_redis_opensearch"
    WARM = "warm_parquet_clickhouse"
    COLD = "cold_s3_minio"
    EXPIRED = "expired_purge"


class TieredStorageManager:
    """Classifies alert/flow records by age and applies optional GDPR IP anonymization."""

    def __init__(
        self,
        hot_days: int = 7,
        warm_days: int = 90,
        cold_days: int = 365,
        anonymize_pii_ips: bool = False,
        salt: str = "p22-gdpr-salt",
    ) -> None:
        self.hot_days = hot_days
        self.warm_days = warm_days
        self.cold_days = cold_days
        self.anonymize_pii_ips = anonymize_pii_ips
        self.salt = salt

    def classify_tier(self, record_ts: float, now_ts: float | None = None) -> StorageTier:
        now = now_ts or time.time()
        age_days = max(0.0, (now - record_ts) / 86400.0)
        if age_days <= self.hot_days:
            return StorageTier.HOT
        if age_days <= self.warm_days:
            return StorageTier.WARM
        if age_days <= self.cold_days:
            return StorageTier.COLD
        return StorageTier.EXPIRED

    def anonymize_ip(self, ip_str: str) -> str:
        if not self.anonymize_pii_ips:
            return ip_str
        digest = hashlib.sha256(f"{self.salt}:{ip_str}".encode("utf-8")).hexdigest()[:12]
        return f"anon_{digest}"

    def prepare_for_storage(self, record: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(record)
        if self.anonymize_pii_ips:
            for key in ("src_ip", "dst_ip", "host_ip"):
                if key in out and out[key]:
                    out[key] = self.anonymize_ip(str(out[key]))
        out["storage_tier"] = self.classify_tier(float(out.get("timestamp", time.time()))).value
        return out
