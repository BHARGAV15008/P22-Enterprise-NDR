"""
Unified JWT + Refresh Token + OIDC/Deep-Link Auth Service for Web & Desktop.

Supports:
- Single user account across Cloud Web and Tauri Desktop
- Rotating Refresh Tokens
- Browser SSO -> Desktop deep-link (`p22ndr://auth/callback?code=...`) exchange
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from api.auth.rbacManager import RBACManager, Role


@dataclass
class AuthSession:
    user_id: str
    role: str
    tenant_id: str
    access_token: str
    refresh_token: str
    expires_at: float
    provider: str = "jwt"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "role": self.role,
            "tenant_id": self.tenant_id,
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "expires_at": self.expires_at,
            "provider": self.provider,
        }


class UnifiedAuthService:
    """Issues & refreshes JWT sessions and handles Desktop deep-link SSO callbacks."""

    def __init__(self, rbac: Optional[RBACManager] = None, access_ttl_sec: int = 900, refresh_ttl_sec: int = 604800) -> None:
        self.rbac = rbac or RBACManager()
        self.access_ttl_sec = access_ttl_sec
        self.refresh_ttl_sec = refresh_ttl_sec
        self._refresh_tokens: Dict[str, Dict[str, Any]] = {}
        self._deeplink_codes: Dict[str, Dict[str, Any]] = {}

    def login(self, user_id: str, role: str = Role.SOC_TIER2.value, tenant_id: str = "default", provider: str = "jwt") -> AuthSession:
        access = self.rbac.issue_jwt(user_id=user_id, role=role, tenant_id=tenant_id, ttl_sec=self.access_ttl_sec)
        refresh = f"rt_{secrets.token_urlsafe(32)}"
        now = time.time()
        self._refresh_tokens[refresh] = {
            "user_id": user_id,
            "role": role,
            "tenant_id": tenant_id,
            "provider": provider,
            "expires_at": now + self.refresh_ttl_sec,
        }
        return AuthSession(
            user_id=user_id,
            role=role,
            tenant_id=tenant_id,
            access_token=access,
            refresh_token=refresh,
            expires_at=now + self.access_ttl_sec,
            provider=provider,
        )

    def refresh_session(self, refresh_token: str) -> AuthSession:
        rec = self._refresh_tokens.pop(refresh_token, None)
        if rec is None or rec["expires_at"] < time.time():
            raise ValueError("Invalid or expired refresh token")
        return self.login(
            user_id=rec["user_id"],
            role=rec["role"],
            tenant_id=rec["tenant_id"],
            provider=rec["provider"],
        )

    def create_deeplink_callback(self, user_id: str, role: str = Role.SOC_TIER2.value, tenant_id: str = "default") -> str:
        """Create one-time SSO code for `p22ndr://auth/callback?code=...`."""
        code = f"dl_{secrets.token_urlsafe(24)}"
        self._deeplink_codes[code] = {
            "user_id": user_id,
            "role": role,
            "tenant_id": tenant_id,
            "expires_at": time.time() + 120.0,
        }
        return f"p22ndr://auth/callback?code={code}"

    def exchange_deeplink_code(self, code: str) -> AuthSession:
        rec = self._deeplink_codes.pop(code, None)
        if rec is None or rec["expires_at"] < time.time():
            raise ValueError("Invalid or expired deep-link auth code")
        return self.login(
            user_id=rec["user_id"],
            role=rec["role"],
            tenant_id=rec["tenant_id"],
            provider="oidc_deeplink",
        )
