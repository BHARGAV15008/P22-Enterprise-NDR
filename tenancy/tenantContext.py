"""
Tenant Context — isolation primitives for the multi-tenant control plane
=========================================================================
Every request, stream message, Redis key and WebSocket frame carries
``tenant_id`` / ``site_id`` / ``sensor_id``. This module provides:

* :class:`TenantContext` — immutable identity bundle resolved per request.
* :class:`TenantContextVar` — contextvar propagation for async pipelines.
* :func:`namespacedKey` — Redis/Streams key namespacing
  (``ndr:{tenant_id}:{site_id}:{entity}``), the single choke point that
  guarantees tenant isolation in state stores.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_TENANT_ID = "default"
DEFAULT_SITE_ID = "main"

_TENANT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

DEFAULT_INTERNAL_CIDRS = [
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8",
    "169.254.0.0/16", "fc00::/7",
]


@dataclass(frozen=True)
class TenantContext:
    """Immutable per-request tenant identity."""

    tenantId: str = DEFAULT_TENANT_ID
    siteId: str = DEFAULT_SITE_ID
    sensorId: Optional[str] = None
    userId: Optional[str] = None
    role: Optional[str] = None
    requestId: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    def validate(self) -> None:
        for label, value in (("tenantId", self.tenantId), ("siteId", self.siteId)):
            if not _TENANT_PATTERN.match(value or ""):
                raise ValueError(f"Invalid {label}: {value!r}")

    def toDict(self) -> Dict[str, Any]:
        return {
            "tenant_id": self.tenantId,
            "site_id": self.siteId,
            "sensor_id": self.sensorId,
            "user_id": self.userId,
            "role": self.role,
            "request_id": self.requestId,
        }

    @classmethod
    def fromDict(cls, payload: Dict[str, Any]) -> "TenantContext":
        ctx = cls(
            tenantId=str(payload.get("tenant_id") or payload.get("tenantId") or DEFAULT_TENANT_ID),
            siteId=str(payload.get("site_id") or payload.get("siteId") or DEFAULT_SITE_ID),
            sensorId=payload.get("sensor_id") or payload.get("sensorId"),
            userId=payload.get("user_id") or payload.get("userId"),
            role=payload.get("role"),
        )
        ctx.validate()
        return ctx


class TenantContextVar:
    """Async-safe holder for the ambient TenantContext."""

    _var: contextvars.ContextVar = contextvars.ContextVar("tenant_context", default=None)

    @classmethod
    def set(cls, ctx: TenantContext) -> contextvars.Token:
        ctx.validate()
        return cls._var.set(ctx)

    @classmethod
    def get(cls) -> TenantContext:
        ctx = cls._var.get()
        if ctx is None:
            ctx = TenantContext()
            cls._var.set(ctx)
        return ctx

    @classmethod
    def reset(cls, token: contextvars.Token) -> None:
        cls._var.reset(token)


def namespacedKey(ctx: TenantContext, *parts: Any) -> str:
    """
    Build a tenant-isolated state-store key:

        ``ndr:{tenant_id}:{site_id}:{part1}:{part2}...``

    All correlation engines MUST go through this helper so that Redis keys,
    Kafka partition keys and WebSocket rooms can never cross tenants.
    """
    segments = [ctx.tenantId, ctx.siteId]
    for part in parts:
        if part is not None and str(part) != "":
            segments.append(str(part))
    return ":".join(["ndr"] + segments)


def streamPartitionKey(ctx: TenantContext, sensorId: Optional[str] = None) -> str:
    """Kafka/Redis Streams partition key ensuring per-tenant ordered delivery."""
    return f"{ctx.tenantId}:{ctx.siteId}:{sensorId or ctx.sensorId or 'global'}"


def isInternalIp(ip: str, internalCidrs: Optional[list] = None) -> bool:
    """True when the IP belongs to an internal (monitored) network."""
    import ipaddress as _ip

    cidrs = internalCidrs or DEFAULT_INTERNAL_CIDRS
    try:
        addr = _ip.ip_address(ip)
    except ValueError:
        return False
    for cidr in cidrs:
        try:
            if addr in _ip.ip_network(cidr, strict=False):
                return True
        except ValueError:
            continue
    return False


def loadTenantConfig(configPath: str) -> Dict[str, Any]:
    """Load the tenant registry YAML (used by the control plane at startup)."""
    import yaml

    with open(configPath, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return payload


def serializeEvent(event: Dict[str, Any], ctx: TenantContext) -> str:
    """Attach tenant metadata to an event and serialize for transport."""
    enriched = dict(event)
    enriched.setdefault("tenant_id", ctx.tenantId)
    enriched.setdefault("site_id", ctx.siteId)
    if ctx.sensorId:
        enriched.setdefault("sensor_id", ctx.sensorId)
    return json.dumps(enriched, separators=(",", ":"), default=str)
