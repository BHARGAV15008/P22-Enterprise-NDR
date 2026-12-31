"""
RBAC & JWT Authentication for the Multi-Tenant Control Plane
=============================================================
Role definitions, permission matrix and JWT issuance/verification with a
FastAPI dependency for route protection and WebSocket authentication.

Roles
-----
``SuperAdmin``  : platform operator — manages tenants, licenses, fleet.
``TenantAdmin`` : manages one tenant's sites, sensors, playbooks, users.
``SOCAnalyst``  : investigates alerts, triggers containment, downloads PCAP.
``Auditor``     : read-only access to incidents, dashboards, audit trail.
"""

from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import jwt as pyjwt

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Role model
# --------------------------------------------------------------------------- #
ROLES = ("SuperAdmin", "TenantAdmin", "SOCAnalyst", "Auditor")

PERMISSIONS: Dict[str, frozenset] = {
    "SuperAdmin": frozenset({
        "tenants:manage", "tenants:read", "licensing:manage", "fleet:read",
        "alerts:read", "alerts:respond", "pcap:download", "sensors:manage",
        "playbooks:manage", "dashboard:read", "crypto:read", "shadowai:read",
        "settings:manage", "feedback:submit",
    }),
    "TenantAdmin": frozenset({
        "tenants:read", "sensors:manage", "playbooks:manage", "alerts:read",
        "alerts:respond", "pcap:download", "dashboard:read", "crypto:read",
        "shadowai:read", "licensing:read", "feedback:submit",
    }),
    "SOCAnalyst": frozenset({
        "alerts:read", "alerts:respond", "pcap:download", "dashboard:read",
        "crypto:read", "shadowai:read", "feedback:submit",
    }),
    "Auditor": frozenset({
        "alerts:read", "dashboard:read", "crypto:read", "shadowai:read",
    }),
}


class AuthorizationError(PermissionError):
    """Raised when the caller lacks a required permission."""


@dataclass
class AuthenticatedPrincipal:
    """Resolved identity attached to a request."""

    userId: str
    role: str
    tenantId: str
    siteId: str = "main"
    permissions: frozenset = frozenset()
    sessionId: str = ""

    def hasPermission(self, permission: str) -> bool:
        return permission in self.permissions

    def require(self, permission: str) -> None:
        if not self.hasPermission(permission):
            raise AuthorizationError(
                f"Role '{self.role}' lacks required permission '{permission}'"
            )

    def toDict(self) -> Dict[str, Any]:
        return {
            "user_id": self.userId,
            "role": self.role,
            "tenant_id": self.tenantId,
            "site_id": self.siteId,
            "permissions": sorted(self.permissions),
            "session_id": self.sessionId,
        }


class JWTAuthManager:
    """
    Issues and verifies HS256/RS256 JWTs carrying tenant + role claims.

    Tokens are short-lived access tokens; a refresh token registry is kept
    in-process (Redis in production deployments via ``store``).
    """

    def __init__(
        self,
        secretKey: Optional[str] = None,
        algorithm: str = "HS256",
        accessTokenTtlSeconds: int = 3600,
        refreshTokenTtlSeconds: int = 12 * 3600,
        issuer: str = "p22-ndr",
        audience: str = "p22-ndr-console",
    ) -> None:
        self.secretKey = secretKey or os.environ.get(
            "P22_JWT_SECRET", "change-me-" + secrets.token_hex(16)
        )
        self.algorithm = algorithm
        self.accessTtl = accessTokenTtlSeconds
        self.refreshTtl = refreshTokenTtlSeconds
        self.issuer = issuer
        self.audience = audience
        self._refreshStore: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ #
    def issueAccessToken(
        self,
        userId: str,
        role: str,
        tenantId: str,
        siteId: str = "main",
        extraClaims: Optional[Dict[str, Any]] = None,
    ) -> str:
        if role not in ROLES:
            raise ValueError(f"Unknown role: {role}. Valid: {ROLES}")
        now = int(time.time())
        payload: Dict[str, Any] = {
            "sub": userId,
            "role": role,
            "tenant_id": tenantId,
            "site_id": siteId,
            "perms": sorted(PERMISSIONS.get(role, frozenset())),
            "iss": self.issuer,
            "aud": self.audience,
            "iat": now,
            "exp": now + self.accessTtl,
            "jti": uuid.uuid4().hex,
        }
        if extraClaims:
            payload.update(extraClaims)
        return pyjwt.encode(payload, self.secretKey, algorithm=self.algorithm)

    def issueTokenPair(
        self,
        userId: str,
        role: str,
        tenantId: str,
        siteId: str = "main",
    ) -> Dict[str, Any]:
        accessToken = self.issueAccessToken(userId, role, tenantId, siteId)
        refreshToken = uuid.uuid4().hex + uuid.uuid4().hex
        self._refreshStore[refreshToken] = {
            "userId": userId, "role": role, "tenantId": tenantId, "siteId": siteId,
            "expiresAt": time.time() + self.refreshTtl,
        }
        return {
            "access_token": accessToken,
            "refresh_token": refreshToken,
            "token_type": "bearer",
            "expires_in": self.accessTtl,
            "role": role,
            "tenant_id": tenantId,
        }

    def verifyAccessToken(self, token: str) -> AuthenticatedPrincipal:
        """Verify a JWT and return the principal; raises on any failure."""
        try:
            payload = pyjwt.decode(
                token,
                self.secretKey,
                algorithms=[self.algorithm],
                audience=self.audience,
                issuer=self.issuer,
                options={"require": ["exp", "sub", "role", "tenant_id"]},
            )
        except pyjwt.ExpiredSignatureError as exc:
            raise AuthorizationError("Token expired") from exc
        except pyjwt.InvalidTokenError as exc:
            raise AuthorizationError(f"Invalid token: {exc}") from exc

        role = payload.get("role", "")
        if role not in ROLES:
            raise AuthorizationError(f"Unknown role in token: {role}")

        return AuthenticatedPrincipal(
            userId=payload["sub"],
            role=role,
            tenantId=payload["tenant_id"],
            siteId=payload.get("site_id", "main"),
            permissions=PERMISSIONS.get(role, frozenset()),
            sessionId=payload.get("jti", ""),
        )

    def refreshSession(self, refreshToken: str) -> Dict[str, Any]:
        entry = self._refreshStore.get(refreshToken)
        if entry is None:
            raise AuthorizationError("Unknown refresh token")
        if entry["expiresAt"] < time.time():
            self._refreshStore.pop(refreshToken, None)
            raise AuthorizationError("Refresh token expired")
        # rotate
        self._refreshStore.pop(refreshToken, None)
        return self.issueTokenPair(entry["userId"], entry["role"], entry["tenantId"], entry["siteId"])

    def revokeRefresh(self, refreshToken: str) -> bool:
        return self._refreshStore.pop(refreshToken, None) is not None

    # ------------------------------------------------------------------ #
    def authenticateWebSocket(self, token: Optional[str], requiredPermission: str = "alerts:read",
                              tenantId: Optional[str] = None) -> AuthenticatedPrincipal:
        """
        Authenticate a WebSocket handshake (token passed as query param or
        first frame). Tenant isolation is enforced: principals can only
        subscribe to their own tenant's rooms unless SuperAdmin.
        """
        if not token:
            raise AuthorizationError("WebSocket authentication token missing")
        principal = self.verifyAccessToken(token)
        principal.require(requiredPermission)
        if tenantId and principal.role != "SuperAdmin" and principal.tenantId != tenantId:
            raise AuthorizationError("Cross-tenant WebSocket subscription denied")
        return principal


# --------------------------------------------------------------------------- #
# Enrollment tokens for sensor onboarding
# --------------------------------------------------------------------------- #
class EnrollmentTokenService:
    """
    One-line sensor onboarding: tenants generate short-lived enrollment tokens
    that the sensor installer exchanges for its long-lived mTLS credentials.
    """

    def __init__(self, ttlSeconds: int = 900) -> None:
        self.ttlSeconds = ttlSeconds
        self._tokens: Dict[str, Dict[str, Any]] = {}

    def create(self, tenantId: str, siteId: str, sensorCount: int = 1,
               createdBy: str = "system") -> Dict[str, Any]:
        token = "enr_" + secrets.token_urlsafe(24)
        entry = {
            "token": token,
            "tenant_id": tenantId,
            "site_id": siteId,
            "maxSensors": sensorCount,
            "createdBy": createdBy,
            "createdAt": time.time(),
            "expiresAt": time.time() + self.ttlSeconds,
            "redeemedBy": [],
        }
        self._tokens[token] = entry
        return entry

    def redeem(self, token: str, sensorId: str) -> Dict[str, Any]:
        entry = self._tokens.get(token)
        if entry is None:
            raise ValueError("Invalid enrollment token")
        if entry["expiresAt"] < time.time():
            self._tokens.pop(token, None)
            raise ValueError("Enrollment token expired")
        if len(entry["redeemedBy"]) >= entry["maxSensors"]:
            raise ValueError("Enrollment token fully redeemed")
        entry["redeemedBy"].append(sensorId)
        return {
            "sensor_id": sensorId,
            "tenant_id": entry["tenant_id"],
            "site_id": entry["site_id"],
            "enrolled_at": time.time(),
        }

    def status(self, token: str) -> Dict[str, Any]:
        entry = self._tokens.get(token)
        if entry is None:
            raise ValueError("Invalid enrollment token")
        return {
            "tenant_id": entry["tenant_id"],
            "site_id": entry["site_id"],
            "redeemed": len(entry["redeemedBy"]),
            "maxSensors": entry["maxSensors"],
            "expiresIn": max(0, int(entry["expiresAt"] - time.time())),
        }
