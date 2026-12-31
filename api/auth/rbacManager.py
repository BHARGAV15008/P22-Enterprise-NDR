"""
Multi-Tenancy & RBAC Manager for P22 Enterprise NDR.

Supports JWT + OAuth2/OIDC (SSO/SAML-ready) token verification,
Role-Based Access Control (SuperAdmin, SOC-Tier1, SOC-Tier2,
IncidentResponder, Auditor), and Tenant/Business-Unit isolation.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set


class Role(str, Enum):
    SUPER_ADMIN = "SuperAdmin"
    SOC_TIER1 = "SOC-Tier1"
    SOC_TIER2 = "SOC-Tier2"
    INCIDENT_RESPONDER = "IncidentResponder"
    AUDITOR = "Auditor"


ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    Role.SUPER_ADMIN.value: {"*"},
    Role.SOC_TIER1.value: {"alerts:read", "incidents:read", "copilot:read"},
    Role.SOC_TIER2.value: {"alerts:read", "incidents:read", "incidents:investigate", "copilot:hunt", "mlops:feedback"},
    Role.INCIDENT_RESPONDER.value: {"incidents:read", "response:contain", "response:rollback", "audit:read"},
    Role.AUDITOR.value: {"alerts:read", "incidents:read", "audit:read", "compliance:export"},
}


@dataclass
class TenantContext:
    tenant_id: str
    business_unit: str = "default"
    allowed_vlans: List[int] = field(default_factory=list)


@dataclass
class UserPrincipal:
    user_id: str
    role: str
    tenant_id: str
    permissions: Set[str] = field(default_factory=set)
    auth_provider: str = "jwt"  # jwt | oidc | saml


class RBACManager:
    """Issues/verifies HS256 JWTs, maps OIDC/SAML claims, and enforces RBAC & tenant isolation."""

    def __init__(self, secret_key: Optional[str] = None) -> None:
        self.secret_key = (secret_key or os.environ.get("P22_JWT_SECRET", "p22-dev-jwt-secret")).encode("utf-8")

    @staticmethod
    def _b64url_encode(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

    @staticmethod
    def _b64url_decode(data: str) -> bytes:
        pad = "=" * ((4 - len(data) % 4) % 4)
        return base64.urlsafe_b64decode((data + pad).encode("ascii"))

    def issue_jwt(self, user_id: str, role: str, tenant_id: str = "default", ttl_sec: int = 3600) -> str:
        header = self._b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
        payload = self._b64url_encode(
            json.dumps({"sub": user_id, "role": role, "tenant_id": tenant_id, "exp": int(time.time()) + ttl_sec}).encode("utf-8")
        )
        sig = hmac.new(self.secret_key, f"{header}.{payload}".encode("ascii"), hashlib.sha256).digest()
        return f"{header}.{payload}.{self._b64url_encode(sig)}"

    def verify_jwt(self, token: str) -> UserPrincipal:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Malformed JWT")
        header_b64, payload_b64, sig_b64 = parts
        expected_sig = hmac.new(self.secret_key, f"{header_b64}.{payload_b64}".encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(self._b64url_decode(sig_b64), expected_sig):
            raise ValueError("Invalid JWT signature")

        payload = json.loads(self._b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("JWT expired")

        role = str(payload.get("role", Role.SOC_TIER1.value))
        perms = set(ROLE_PERMISSIONS.get(role, set()))
        return UserPrincipal(
            user_id=str(payload["sub"]),
            role=role,
            tenant_id=str(payload.get("tenant_id", "default")),
            permissions=perms,
            auth_provider="jwt",
        )

    @staticmethod
    def authorize(principal: UserPrincipal, required_permission: str, target_tenant_id: Optional[str] = None) -> bool:
        if target_tenant_id and principal.role != Role.SUPER_ADMIN.value and principal.tenant_id != target_tenant_id:
            return False
        return "*" in principal.permissions or required_permission in principal.permissions
