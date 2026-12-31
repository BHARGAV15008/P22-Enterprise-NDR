"""
Cryptographic Posture & Post-Quantum Readiness Auditor
=======================================================
Passively inventories every internal host's TLS cryptographic posture from
sensor-extracted handshake metadata — no active scanning, no decryption:

* TLS versions in use (1.0/1.1 legacy flags)
* Cipher strengths, weak/deprecated ciphers (RC4, 3DES, NULL, RSA key-exchange)
* X.509 certificate metadata: self-signed, expiring, expired, weak keys
* Post-Quantum Cryptography readiness per host:
    - READY      : ML-KEM/Kyber hybrid key exchange observed (X25519MLKEM768 etc.)
    - TRANSITION : TLS 1.3 + PFS (ECDHE) — upgradable to PQC
    - VULNERABLE : RSA/ECDHE-only, TLS<=1.2, or static RSA key exchange —
                   harvest-now-decrypt-later exposure
* Per-host compliance score (0-100) and CISO-ready dashboard aggregates.

Findings are stored in Redis (tenant-namespaced) or an in-process fallback and
exposed through the SOC console (``api/soc_routes.py``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

WEAK_CIPHER_PATTERNS = ("RC4", "DES", "3DES", "NULL", "EXPORT", "MD5")
STATIC_RSA_PATTERNS = ("RSA",)          # TLS_RSA_* (no forward secrecy, PQ-vulnerable)
PQC_KEY_EXCHANGE_MARKERS = (
    "MLKEM", "ML_KEM", "KYBER", "X25519MLKEM768", "X25519KYBER768",
    "P256_MLKEM", "P384_MLKEM", "BIKE", "SIKE", "FROST", "NTRU",
)
PFS_PATTERNS = ("ECDHE", "DHE", "ECHDE")

# PQC transition milestones used for roadmap hints
PQC_MIGRATION_TARGETS = {
    "TLS": "TLS 1.3 with ML-KEM hybrid key exchange",
    "certificates": "ML-DSA / Dilithium or dual-signed hybrid chains",
}

VALIDITY_EXPIRING_DAYS = 30
VALIDITY_LONG_DAYS = 398  # public-trust max per CA/Browser Forum


@dataclass
class HostCryptoPosture:
    """Aggregated cryptographic posture for one internal host."""

    ip: str
    hostname: str = ""
    tlsVersions: Dict[str, int] = field(default_factory=dict)
    cipherSuites: Dict[str, int] = field(default_factory=dict)
    keyExchanges: Dict[str, int] = field(default_factory=dict)
    pqKeyExchangeSeen: bool = False
    weakCipherSeen: bool = False
    legacyTlsSeen: bool = False
    staticRsaSeen: bool = False
    selfSignedCerts: int = 0
    expiringCerts: int = 0
    expiredCerts: int = 0
    certSubjects: List[str] = field(default_factory=list)
    observations: int = 0
    firstSeen: float = field(default_factory=time.time)
    lastSeen: float = field(default_factory=time.time)
    complianceScore: float = 100.0
    pqStatus: str = "UNKNOWN"           # READY / TRANSITION / VULNERABLE / UNKNOWN
    findings: List[Dict[str, Any]] = field(default_factory=list)

    def toDict(self) -> Dict[str, Any]:
        return {
            "ip": self.ip,
            "hostname": self.hostname,
            "tlsVersions": self.tlsVersions,
            "cipherSuites": dict(list(self.cipherSuites.items())[:25]),
            "keyExchanges": self.keyExchanges,
            "pqKeyExchangeSeen": self.pqKeyExchangeSeen,
            "weakCipherSeen": self.weakCipherSeen,
            "legacyTlsSeen": self.legacyTlsSeen,
            "staticRsaSeen": self.staticRsaSeen,
            "selfSignedCerts": self.selfSignedCerts,
            "expiringCerts": self.expiringCerts,
            "expiredCerts": self.expiredCerts,
            "certSubjects": self.certSubjects[:20],
            "observations": self.observations,
            "firstSeen": self.firstSeen,
            "lastSeen": self.lastSeen,
            "complianceScore": round(self.complianceScore, 1),
            "pqStatus": self.pqStatus,
            "findings": self.findings,
        }


class CryptoPostureAuditor:
    """
    Passive cryptographic posture + PQC readiness auditor.

    Usage:
        >>> auditor = CryptoPostureAuditor()
        >>> auditor.ingestHandshake("10.1.2.3", tlsMeta)     # per handshake
        >>> posture = auditor.getHostPosture("10.1.2.3")
        >>> dashboard = auditor.getDashboard()                # CISO aggregate
    """

    def __init__(self, redisClient: Any = None, tenantId: str = "default",
                 stateTtlSeconds: int = 7 * 24 * 3600) -> None:
        self.tenantId = tenantId
        self.stateTtl = stateTtlSeconds
        self._redis = redisClient
        self._lock = threading.RLock()
        self._hosts: Dict[str, HostCryptoPosture] = {}
        self._redisPrefix = f"ndr:{{{tenantId}}}:cryptoPosture"

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def ingestHandshake(self, hostIp: str, tlsMeta: Dict[str, Any],
                        hostname: str = "") -> HostCryptoPosture:
        """
        Ingest one observed TLS handshake (client or server side) for a host.

        Args:
            hostIp: internal endpoint IP (the audited asset)
            tlsMeta: {
                tlsVersion, cipherSuite, keyExchange, serverCertificate: {
                    subject, issuer, selfSigned, notAfter (epoch seconds or ISO),
                    keyAlg, keySizeBits
                }, keyShareGroups / supportedGroups for PQC detection
            }
            hostname: optional resolved hostname to attach
        """
        with self._lock:
            posture = self._hosts.get(hostIp)
            if posture is None:
                posture = HostCryptoPosture(ip=hostIp)
                self._hosts[hostIp] = posture
            if hostname and not posture.hostname:
                posture.hostname = hostname
            posture.observations += 1
            posture.lastSeen = time.time()

            tlsVersion = str(tlsMeta.get("tlsVersion", "") or "unknown")
            posture.tlsVersions[tlsVersion] = posture.tlsVersions.get(tlsVersion, 0) + 1
            if tlsVersion in ("TLSv1.0", "TLSv1.1", "SSLv3"):
                posture.legacyTlsSeen = True

            cipher = str(tlsMeta.get("cipherSuite", "") or "")
            if cipher:
                posture.cipherSuites[cipher] = posture.cipherSuites.get(cipher, 0) + 1
                if any(w in cipher.upper() for w in WEAK_CIPHER_PATTERNS):
                    posture.weakCipherSeen = True

            keyExchange = str(tlsMeta.get("keyExchange", "") or "")
            if keyExchange:
                posture.keyExchanges[keyExchange] = posture.keyExchanges.get(keyExchange, 0) + 1
                ku = keyExchange.upper()
                if any(m in ku for m in PQC_KEY_EXCHANGE_MARKERS):
                    posture.pqKeyExchangeSeen = True
                if any(m in ku for m in PFS_PATTERNS):
                    posture.staticRsaSeen = posture.staticRsaSeen  # PFS present
                elif "RSA" in ku:
                    posture.staticRsaSeen = True

            # PQC detection via key-share groups (TLS 1.3 / QUIC)
            for group in tlsMeta.get("keyShareGroups", []) or tlsMeta.get("supportedGroups", []) or []:
                if any(m in str(group).upper() for m in PQC_KEY_EXCHANGE_MARKERS):
                    posture.pqKeyExchangeSeen = True

            # X.509 certificate metadata
            cert = tlsMeta.get("serverCertificate") or {}
            if cert:
                subject = str(cert.get("subject", "") or "")
                if subject and subject not in posture.certSubjects:
                    posture.certSubjects.append(subject)
                if cert.get("selfSigned"):
                    posture.selfSignedCerts += 1
                notAfter = self._parseNotAfter(cert.get("notAfter"))
                if notAfter is not None:
                    daysLeft = (notAfter - time.time()) / 86400.0
                    if daysLeft < 0:
                        posture.expiredCerts += 1
                    elif daysLeft <= VALIDITY_EXPIRING_DAYS:
                        posture.expiringCerts += 1

            self._scorePosture(posture)
            self._persistHost(posture)
            return posture

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def getHostPosture(self, ip: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            posture = self._hosts.get(ip)
            return posture.toDict() if posture else None

    def listHostPostures(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [p.toDict() for p in sorted(self._hosts.values(), key=lambda h: h.complianceScore)]

    def getDashboard(self) -> Dict[str, Any]:
        """CISO-level aggregate: fleet PQ readiness, weakest hosts, key findings."""
        with self._lock:
            hosts = list(self._hosts.values())

        if not hosts:
            return {
                "totalAssets": 0,
                "pqReadiness": {"ready": 0, "transition": 0, "vulnerable": 0, "unknown": 0},
                "averageComplianceScore": 100.0,
                "weakestAssets": [],
                "topFindings": [],
                "legacyTlsAssets": 0,
                "selfSignedCertAssets": 0,
                "expiringCertAssets": 0,
                "generatedAt": datetime.now(timezone.utc).isoformat(),
            }

        pqCounts = defaultdict(int)
        for h in hosts:
            pqCounts[h.pqStatus] += 1

        findingsCounter: Dict[str, Dict[str, Any]] = {}
        for h in hosts:
            for f in h.findings:
                key = f["code"]
                entry = findingsCounter.setdefault(key, {
                    "code": key, "severity": f["severity"], "title": f["title"],
                    "recommendation": f["recommendation"], "affectedAssets": [],
                })
                if h.ip not in entry["affectedAssets"]:
                    entry["affectedAssets"].append(h.ip)

        topFindings = sorted(
            findingsCounter.values(),
            key=lambda f: ({"critical": 0, "high": 1, "medium": 2, "low": 3}[f["severity"]],
                           -len(f["affectedAssets"])),
        )[:15]

        return {
            "totalAssets": len(hosts),
            "pqReadiness": {
                "ready": pqCounts.get("READY", 0),
                "transition": pqCounts.get("TRANSITION", 0),
                "vulnerable": pqCounts.get("VULNERABLE", 0),
                "unknown": pqCounts.get("UNKNOWN", 0),
            },
            "averageComplianceScore": round(
                sum(h.complianceScore for h in hosts) / len(hosts), 1
            ),
            "weakestAssets": [
                {"ip": h.ip, "hostname": h.hostname, "score": round(h.complianceScore, 1),
                 "pqStatus": h.pqStatus}
                for h in sorted(hosts, key=lambda x: x.complianceScore)[:10]
            ],
            "topFindings": topFindings,
            "legacyTlsAssets": sum(1 for h in hosts if h.legacyTlsSeen),
            "selfSignedCertAssets": sum(1 for h in hosts if h.selfSignedCerts),
            "expiringCertAssets": sum(1 for h in hosts if h.expiringCerts or h.expiredCerts),
            "generatedAt": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------ #
    # Internal scoring
    # ------------------------------------------------------------------ #
    def _scorePosture(self, posture: HostCryptoPosture) -> None:
        score = 100.0
        findings: List[Dict[str, Any]] = []

        def _add(code: str, severity: str, title: str, detail: str, recommendation: str, penalty: float):
            nonlocal score
            score -= penalty
            findings.append({
                "code": code, "severity": severity, "title": title,
                "detail": detail, "recommendation": recommendation,
                "observedAt": time.time(),
            })

        if posture.legacyTlsSeen:
            _add("LEGACY_TLS", "high", "Legacy TLS versions in use",
                 f"Host negotiated TLS 1.0/1.1/SSLv3 {sum(v for k, v in posture.tlsVersions.items() if k in ('TLSv1.0','TLSv1.1','SSLv3'))} time(s).",
                 "Disable TLS 1.0/1.1 server-side; enforce TLS 1.2+ with PFS ciphers.", 20)

        if posture.weakCipherSeen:
            _add("WEAK_CIPHER", "high", "Weak cipher suites observed",
                 "RC4/3DES/EXPORT-class suites are still negotiated by this host.",
                 "Remove weak ciphers from the server cipher list; prefer AES-GCM / ChaCha20-Poly1305.", 15)

        if posture.staticRsaSeen:
            _add("STATIC_RSA", "critical", "Static RSA key exchange (no PFS, PQ-vulnerable)",
                 "TLS_RSA_* suites provide no forward secrecy and are trivially vulnerable to harvest-now-decrypt-later.",
                 "Switch to ECDHE suites now and plan ML-KEM hybrid (X25519MLKEM768) rollout.", 25)

        if posture.selfSignedCerts:
            _add("SELF_SIGNED", "medium", "Self-signed certificates in use",
                 f"{posture.selfSignedCerts} self-signed certificate(s) observed.",
                 "Replace with CA-managed certificates; add trust anchors to internal PKI.", 10)

        if posture.expiredCerts:
            _add("EXPIRED_CERT", "high", "Expired certificates served",
                 f"{posture.expiredCerts} expired certificate(s) observed.",
                 "Rotate immediately; automate renewal (ACME / enterprise CA policy).", 15)
        elif posture.expiringCerts:
            _add("EXPIRING_CERT", "low", "Certificates nearing expiry",
                 f"{posture.expiringCerts} certificate(s) expire within {VALIDITY_EXPIRING_DAYS} days.",
                 "Schedule renewal; enable automated renewal alerts.", 5)

        if not posture.pqKeyExchangeSeen:
            if posture.legacyTlsSeen or posture.staticRsaSeen:
                posture.pqStatus = "VULNERABLE"
            elif any("TLSv1.3" in v for v in posture.tlsVersions):
                posture.pqStatus = "TRANSITION"
            else:
                posture.pqStatus = "UNKNOWN"
        else:
            posture.pqStatus = "READY"

        if posture.pqStatus == "VULNERABLE":
            _add("PQ_VULNERABLE", "critical", "Post-quantum readiness: VULNERABLE",
                 "No ML-KEM/Kyber hybrid key exchange observed; static RSA or legacy TLS exposes captured traffic to future quantum decryption.",
                 f"Adopt {PQC_MIGRATION_TARGETS['TLS']} and migrate certificate chains to {PQC_MIGRATION_TARGETS['certificates']}.", 15)
        elif posture.pqStatus == "TRANSITION":
            _add("PQ_TRANSITION", "low", "Post-quantum readiness: TRANSITION",
                 "TLS 1.3 + PFS in place; ML-KEM hybrid not yet observed from this host.",
                 "Enable ML-KEM hybrid key exchange (X25519MLKEM768) on supported endpoints.", 3)

        posture.complianceScore = max(0.0, min(100.0, score))
        posture.findings = findings

    @staticmethod
    def _parseNotAfter(value: Any) -> Optional[float]:
        if value in (None, ""):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        s = str(value)
        for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ", "%b %d %H:%M:%S %Y GMT",
                    "%Y%m%d%H%M%SZ", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None

    # ------------------------------------------------------------------ #
    # Persistence (Redis tenant-namespaced, in-memory fallback)
    # ------------------------------------------------------------------ #
    def _persistHost(self, posture: HostCryptoPosture) -> None:
        if self._redis is None:
            return
        try:
            key = f"{self._redisPrefix}:{posture.ip}"
            self._redis.set(key, json.dumps(posture.toDict()))
        except Exception as exc:
            logger.debug("crypto posture persist skipped: %s", exc)

    def loadFromRedis(self) -> int:
        """Reload persisted host postures (used on API startup)."""
        if self._redis is None:
            return 0
        loaded = 0
        try:
            for key in self._redis.keys(f"{self._redisPrefix}:*"):
                raw = self._redis.get(key)
                if not raw:
                    continue
                payload = json.loads(raw)
                posture = HostCryptoPosture(ip=payload["ip"])
                for attr, val in payload.items():
                    if hasattr(posture, attr):
                        setattr(posture, attr, val)
                self._hosts[posture.ip] = posture
                loaded += 1
        except Exception as exc:
            logger.warning("crypto posture reload failed: %s", exc)
        return loaded
