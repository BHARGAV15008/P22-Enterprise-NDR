"""
Passive Identity Attribution & Asset Auto-Discovery Engine
===========================================================
Maps raw IPs to rich asset identities by passively parsing protocol metadata
the sensor already observes — no agents, no active scanning:

* **DHCP**        — lease messages bind IP <-> MAC <-> hostname
* **DNS / mDNS**  — query/response patterns bind IP <-> FQDN
* **Kerberos**    — AS-REQ/TGS-REQ name strings bind IP <-> AD principal
* **LDAP**        — bind DN / search filters expose user + OU context
* **Syslog/Webhooks** — structured host/user enrichment from EDR/CMDB feeds

Result: per-tenant asset inventory with hostname, OS family, associated user
identities (AD/Okta), and asset role classification (Domain Controller,
NAT Gateway, CDN/Load Balancer, Backup Server, Workstation, Server, Unknown).
Roles drive noise suppression thresholds and risk weighting downstream.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from encryptedTrafficIDS.tenancy.tenantContext import TenantContext, namespacedKey

logger = logging.getLogger(__name__)

MAC_PATTERN = re.compile(r"\b([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")
HOSTNAME_PATTERN = re.compile(r"\b([a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+)\b")
KERB_PRINCIPAL_PATTERN = re.compile(r"\b([A-Za-z0-9._-]+)@([A-Z0-9._-]+)\b", re.IGNORECASE)
LDAP_DN_PATTERN = re.compile(r"\b(?:CN|UID)=([^,]+),", re.IGNORECASE)

OS_HINTS = {
    "windows": ("windows", "win32", "nt 10", "nt 6", "microsoft"),
    "linux": ("linux", "ubuntu", "centos", "debian", "rhel", "fedora", "suse"),
    "macos": ("macos", "os x", "macintosh", "darwin"),
    "ios": ("iphone", "ipad", "ios"),
    "android": ("android",),
    "network-device": ("cisco", "juniper", "arista", "fortigate", "palo-alto", "linux router"),
}

KNOWN_PORT_ROLES = {
    53: "dns_server", 88: "domain_controller", 389: "domain_controller",
    636: "domain_controller", 445: "file_server", 3389: "rdp_host",
    22: "ssh_host", 80: "web_server", 443: "web_server", 3306: "database",
    5432: "database", 1433: "database", 25: "mail_server", 123: "ntp_server",
    500: "vpn_gateway", 4500: "vpn_gateway", 161: "network_device",
}

CDN_SNI_SUFFIXES = (
    "cloudfront.net", "akamai.net", "akamaiedge.net", "azureedge.net",
    "cloudflare.net", "cdn.jsdelivr.net", "googleusercontent.com",
    "amazonaws.com", "azurewebsites.net", "edgekey.net", "fastly.net",
)


@dataclass
class AssetIdentity:
    """Identity record for one observed asset."""

    ip: str
    hostname: str = ""
    mac: str = ""
    osFamily: str = "unknown"
    users: List[str] = field(default_factory=list)
    role: str = "unknown"
    subnets: List[str] = field(default_factory=list)
    confidence: float = 0.0
    firstSeen: float = field(default_factory=time.time)
    lastSeen: float = field(default_factory=time.time)
    sources: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)

    def merge(self, other: "AssetIdentity") -> None:
        if other.hostname and not self.hostname:
            self.hostname = other.hostname
        if other.mac and not self.mac:
            self.mac = other.mac
        if other.osFamily != "unknown" and self.osFamily == "unknown":
            self.osFamily = other.osFamily
        for user in other.users:
            if user not in self.users:
                self.users.append(user)
        for src in other.sources:
            if src not in self.sources:
                self.sources.append(src)
        self.confidence = min(1.0, self.confidence + other.confidence * 0.35)
        self.lastSeen = max(self.lastSeen, other.lastSeen)
        self.attributes.update(other.attributes)

    def toDict(self) -> Dict[str, Any]:
        return {
            "ip": self.ip,
            "hostname": self.hostname,
            "mac": self.mac,
            "osFamily": self.osFamily,
            "users": self.users,
            "role": self.role,
            "subnets": self.subnets,
            "confidence": round(self.confidence, 3),
            "firstSeen": self.firstSeen,
            "lastSeen": self.lastSeen,
            "sources": self.sources,
            "attributes": self.attributes,
        }


class AssetIdentityEngine:
    """
    Passive identity & asset mapper. Thread-safe, Redis-backed per tenant with
    an in-process fallback so air-gapped and single-node installs both work.
    """

    def __init__(self, redisClient: Any = None, tenantId: str = "default") -> None:
        self._redis = redisClient
        self.tenantId = tenantId
        self._prefix = f"ndr:{{{tenantId}}}:assets"
        self._lock = threading.RLock()
        self._assets: Dict[str, AssetIdentity] = {}
        self._domainUserToIp: Dict[str, List[str]] = {}
        self._roleOverrides: Dict[str, str] = {}
        self._ipRoleCache: Dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # Passive protocol parsers
    # ------------------------------------------------------------------ #
    def ingestDhcp(self, ip: str, mac: str, hostname: str, messageKind: str = "ack") -> AssetIdentity:
        """Ingest a DHCP lease/ack/request observation."""
        identity = AssetIdentity(
            ip=ip, mac=mac, hostname=hostname.rstrip("."),
            confidence=0.85, sources=["dhcp"], lastSeen=time.time(),
        )
        identity.attributes["dhcpMessageKind"] = messageKind
        return self._mergeIdentity(identity)

    def ingestDns(self, queryName: str, resolvedIp: Optional[str] = None,
                  direction: str = "response") -> Optional[AssetIdentity]:
        """
        Ingest DNS observation. Local zone lookups (RFC1918 answers) bind the
        identity; external domains are only recorded as attributes.
        """
        if not queryName:
            return None
        qname = queryName.rstrip(".").lower()
        identity = AssetIdentity(ip=resolvedIp or "", hostname=qname,
                                 confidence=0.6, sources=["dns"], lastSeen=time.time())
        identity.attributes["lastDnsQuery"] = qname
        if direction == "query":
            identity.attributes["dnsQueryDirection"] = "query"
        return self._mergeIdentity(identity) if resolvedIp else identity

    def ingestKerberos(self, principal: str, ip: str) -> Optional[AssetIdentity]:
        """Ingest Kerberos AS/TGS request: user@REALM seen from this IP."""
        match = KERB_PRINCIPAL_PATTERN.match(principal or "")
        if not match:
            return None
        user, realm = match.group(1), match.group(2)
        identity = AssetIdentity(
            ip=ip, users=[user], osFamily="windows",
            confidence=0.9, sources=["kerberos"], lastSeen=time.time(),
            attributes={"realm": realm},
        )
        result = self._mergeIdentity(identity)
        self._domainUserToIp.setdefault(user.lower(), [])
        if ip not in self._domainUserToIp[user.lower()]:
            self._domainUserToIp[user.lower()].append(ip)
        return result

    def ingestLdap(self, bindDn: str, ip: str) -> Optional[AssetIdentity]:
        """Ingest LDAP bind/search metadata (CN=...,OU=...)."""
        match = LDAP_DN_PATTERN.search(bindDn or "")
        if not match:
            return None
        commonName = match.group(1)
        identity = AssetIdentity(
            ip=ip, users=[commonName], osFamily="windows",
            confidence=0.75, sources=["ldap"], lastSeen=time.time(),
            attributes={"ldapDn": bindDn},
        )
        ou = re.search(r"OU=([^,]+)", bindDn, re.IGNORECASE)
        if ou:
            identity.attributes["organizationalUnit"] = ou.group(1)
        return self._mergeIdentity(identity)

    def ingestSyslog(self, ip: str, message: str) -> Optional[AssetIdentity]:
        """Ingest syslog/Webhook enrichment text (OS strings, hostnames)."""
        if not message:
            return None
        identity = AssetIdentity(ip=ip, confidence=0.5, sources=["syslog"], lastSeen=time.time())
        hostMatch = HOSTNAME_PATTERN.search(message)
        if hostMatch:
            identity.hostname = hostMatch.group(1).lower()
        lowered = message.lower()
        for family, hints in OS_HINTS.items():
            if any(h in lowered for h in hints):
                identity.osFamily = family
                break
        return self._mergeIdentity(identity)

    def ingestServiceObservation(self, ip: str, dstPort: int, sni: str = "",
                                 roleHint: str = "") -> Optional[AssetIdentity]:
        """Infer roles from observed service ports / SNI patterns."""
        identity = AssetIdentity(ip=ip, confidence=0.4, sources=["service"], lastSeen=time.time())
        if sni:
            loweredSni = sni.lower()
            for suffix in CDN_SNI_SUFFIXES:
                if loweredSni.endswith(suffix):
                    identity.role = "cdn_edge"
                    identity.confidence = 0.8
                    break
            else:
                identity.hostname = loweredSni
        if roleHint:
            identity.role = roleHint
        elif dstPort in KNOWN_PORT_ROLES and identity.role == "unknown":
            identity.role = KNOWN_PORT_ROLES[dstPort]
        return self._mergeIdentity(identity)

    def setRoleOverride(self, ip: str, role: str) -> None:
        """TenantAdmin-defined role override (CMDB import / manual pinning)."""
        with self._lock:
            self._roleOverrides[ip] = role
            asset = self._assets.get(ip)
            if asset is not None:
                asset.role = role

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def getAsset(self, ip: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            asset = self._assets.get(ip)
            return asset.toDict() if asset else None

    def listAssets(self, role: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            assets = [a.toDict() for a in self._assets.values()]
        if role:
            assets = [a for a in assets if a["role"] == role]
        return sorted(assets, key=lambda a: -a["confidence"])

    def resolveIpToUser(self, ip: str) -> List[str]:
        with self._lock:
            asset = self._assets.get(ip)
        return list(asset.users) if asset else []

    def resolveUserToIps(self, user: str) -> List[str]:
        return list(self._domainUserToIp.get(user.lower(), []))

    def getAssetRole(self, ip: str) -> str:
        """Role used by noise suppression & risk weighting."""
        with self._lock:
            if ip in self._roleOverrides:
                return self._roleOverrides[ip]
            asset = self._assets.get(ip)
        return asset.role if asset else "unknown"

    def inventorySummary(self) -> Dict[str, Any]:
        with self._lock:
            assets = list(self._assets.values())
        roles: Dict[str, int] = {}
        osCounts: Dict[str, int] = {}
        for a in assets:
            roles[a.role] = roles.get(a.role, 0) + 1
            osCounts[a.osFamily] = osCounts.get(a.osFamily, 0) + 1
        identified = sum(1 for a in assets if a.hostname or a.users)
        return {
            "totalAssets": len(assets),
            "identifiedAssets": identified,
            "identificationRate": round(identified / max(len(assets), 1), 3),
            "roles": roles,
            "osFamilies": osCounts,
        }

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #
    def _mergeIdentity(self, identity: AssetIdentity) -> AssetIdentity:
        with self._lock:
            existing = self._assets.get(identity.ip)
            if existing is None:
                self._assets[identity.ip] = identity
                existing = identity
            else:
                existing.merge(identity)
            if identity.ip in self._roleOverrides:
                existing.role = self._roleOverrides[identity.ip]
            elif existing.role == "unknown":
                existing.role = self._inferRole(existing)
            self._persist(existing)
            return existing

    def _inferRole(self, asset: AssetIdentity) -> str:
        """Heuristic role classification from identity attributes."""
        host = (asset.hostname or "").lower()
        if any(k in host for k in ("dc", "domain", "ad", "kerberos")):
            return "domain_controller"
        if any(k in host for k in ("nat", "gateway", "fw", "proxy", "edge")):
            return "nat_gateway"
        if any(k in host for k in ("backup", "vbr", "veeam", "nas")):
            return "backup_server"
        if any(k in host for k in ("lb", "balancer", "cdn")):
            return "load_balancer"
        if asset.attributes.get("realm") or "kerberos" in asset.sources:
            return "workstation"
        return "server" if asset.confidence > 0.7 else "unknown"

    def _persist(self, asset: AssetIdentity) -> None:
        if self._redis is None:
            return
        try:
            import json as _json
            self._redis.set(f"{self._prefix}:{asset.ip}", _json.dumps(asset.toDict()))
        except Exception as exc:
            logger.debug("asset persist skipped: %s", exc)
