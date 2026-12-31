"""
Telemetry Schemas — wire contract between edge sensors and the NDR core
========================================================================
The single source of truth for sensor->core telemetry envelopes. Consumers
validate every incoming batch against this schema before routing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = 2


def validateEnvelope(envelope: Dict[str, Any]) -> Tuple[bool, str]:
    """Structural validation of one sensor telemetry envelope."""
    if not isinstance(envelope, dict):
        return False, "envelope must be a dict"
    for field in ("tenant_id", "site_id", "sensor_id", "events"):
        if field not in envelope:
            return False, f"missing required field: {field}"
    if not isinstance(envelope["events"], list):
        return False, "events must be a list"
    return True, ""


def validateEvent(event: Dict[str, Any]) -> Tuple[bool, str]:
    """Structural validation of one flow telemetry event."""
    for field in ("flowId", "srcIp", "dstIp"):
        if field not in event:
            return False, f"event missing required field: {field}"
    for numeric in ("pktsC2S", "pktsS2C", "bytesC2S", "bytesS2C"):
        if not isinstance(event.get(numeric, 0), (int, float)):
            return False, f"event field {numeric} must be numeric"
    return True, ""


def normalizeEvent(event: Dict[str, Any], envelope: Dict[str, Any]) -> Dict[str, Any]:
    """Project a raw sensor event onto the canonical flow record consumed by
    the EnterpriseInferenceRouter and correlation engines."""
    packets = event.get("packets") or []
    c2sIats = event.get("c2sIats") or []
    s2cIats = event.get("s2cIats") or []
    burst = event.get("burst") or {}
    tls = event.get("tls") or {}
    return {
        "flowId": event["flowId"],
        "tenantId": envelope["tenant_id"],
        "siteId": envelope.get("site_id", "main"),
        "sensorId": envelope["sensor_id"],
        "timestamp": event.get("startTs") or event.get("sent_at") or 0.0,
        "srcIp": event["srcIp"],
        "dstIp": event["dstIp"],
        "srcPort": int(event.get("srcPort", 0) or 0),
        "dstPort": int(event.get("dstPort", 0) or 0),
        "protocol": event.get("protocol", "tcp"),
        "durationSec": float(event.get("durationSec", 0) or 0),
        "pktsC2S": int(event.get("pktsC2S", 0) or 0),
        "pktsS2C": int(event.get("pktsS2C", 0) or 0),
        "bytesC2S": int(event.get("bytesC2S", 0) or 0),
        "bytesS2C": int(event.get("bytesS2C", 0) or 0),
        "sni": event.get("sni", ""),
        "ja4": event.get("ja4", ""),
        "ja4Verdict": event.get("ja4Verdict", ""),
        "ja4Reason": event.get("ja4Reason", ""),
        "ja4s": event.get("ja4s", ""),
        "isQuic": bool(event.get("isQuic", False)),
        "ech": bool(event.get("ech", False)),
        "quic": ({
            "isQuic": True,
            "version": event.get("quicVersion", ""),
            "echPresent": bool(event.get("ech", False)),
            "sni": event.get("sni", ""),
        } if event.get("isQuic") else {}),
        "tls": tls,
        "tlsEntropy": float(event.get("tlsEntropy", 0.0) or 0.0),
        "tlsEntropyFeatures": event.get("tlsEntropyFeatures") or {},
        "c2sIats": c2sIats,
        "s2cIats": s2cIats,
        "burst": burst,
        "packets": packets,
        "srcInternal": bool(event.get("srcInternal", True)),
        "dstInternal": bool(event.get("dstInternal", False)),
        "userId": event.get("userId", ""),
        "schemaVersion": SCHEMA_VERSION,
    }
