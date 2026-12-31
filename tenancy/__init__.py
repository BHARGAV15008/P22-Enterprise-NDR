"""Tenancy package — multi-tenant isolation, JWT RBAC and enrollment."""

from encryptedTrafficIDS.tenancy.tenantContext import (
    DEFAULT_SITE_ID,
    DEFAULT_TENANT_ID,
    TenantContext,
    TenantContextVar,
    isInternalIp,
    loadTenantConfig,
    namespacedKey,
    serializeEvent,
    streamPartitionKey,
)
from encryptedTrafficIDS.tenancy.rbac import (
    AuthenticatedPrincipal,
    AuthorizationError,
    EnrollmentTokenService,
    JWTAuthManager,
    PERMISSIONS,
    ROLES,
)

__all__ = [
    "DEFAULT_SITE_ID",
    "DEFAULT_TENANT_ID",
    "TenantContext",
    "TenantContextVar",
    "isInternalIp",
    "loadTenantConfig",
    "namespacedKey",
    "serializeEvent",
    "streamPartitionKey",
    "AuthenticatedPrincipal",
    "AuthorizationError",
    "EnrollmentTokenService",
    "JWTAuthManager",
    "PERMISSIONS",
    "ROLES",
]
