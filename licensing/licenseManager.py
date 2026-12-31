"""
Ed25519 License & Metering Engine
==================================
Offline-capable commercial licensing for SaaS and air-gapped deployments:

* **Ed25519 signed licenses** (cryptography library) — the vendor signs a
  canonical JSON payload; products verify with the embedded public key.
* **Enforced dimensions**: licensed Gbps throughput, max sensors, retention
  days, add-on modules (``pqc_audit``, ``shadow_ai``, ``soar``, ``siem_export``).
* **Offline validation**: no network calls. Grace period for expired licenses
  (configurable), tamper detection, and license revocation via next-renewal.
* **Metering**: rolling throughput/sensor counters (Redis when available,
  on-disk journal fallback for air-gapped installs) compared against limits.

CLI:
    python -m encryptedTrafficIDS.licensing.licenseManager generate --tenant acme \
        --gbps 10 --sensors 25 --days 365 --modules pqc_audit,shadow_ai,soar \
        --out acme.license
    python -m encryptedTrafficIDS.licensing.licenseManager verify --file acme.license
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives import serialization

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # encryptedTrafficIDS package root
KEY_DIR = PROJECT_ROOT / "configs" / "licensing"
PRIVATE_KEY_PATH = KEY_DIR / "license_signing_key.pem"
PUBLIC_KEY_PATH = KEY_DIR / "license_public_key.pem"

LICENSE_FORMAT_VERSION = 2
GRACE_PERIOD_DAYS_DEFAULT = 14
METERING_WINDOW_SECONDS = 300.0

ALL_MODULES = ("core", "pqc_audit", "shadow_ai", "soar", "siem_export", "attack_graph")
ALL_TIERS = ("trial", "standard", "professional", "enterprise")


class LicenseError(RuntimeError):
    """Raised for invalid, expired, tampered or out-of-capacity licenses."""


# --------------------------------------------------------------------------- #
# Key management
# --------------------------------------------------------------------------- #
def ensureKeyPair() -> Tuple[bytes, bytes]:
    """Create (once) and return the vendor signing keypair PEMs."""
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    if PRIVATE_KEY_PATH.exists() and PUBLIC_KEY_PATH.exists():
        return (
            PRIVATE_KEY_PATH.read_bytes(),
            PUBLIC_KEY_PATH.read_bytes(),
        )
    privateKey = Ed25519PrivateKey.generate()
    privatePem = privateKey.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    publicPem = privateKey.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    PRIVATE_KEY_PATH.write_bytes(privatePem)
    PUBLIC_KEY_PATH.write_bytes(publicPem)
    logger.info("Generated Ed25519 license signing keypair in %s", KEY_DIR)
    return privatePem, publicPem


def _loadPrivateKey(pem: Optional[bytes] = None) -> Ed25519PrivateKey:
    pemBytes = pem or PRIVATE_KEY_PATH.read_bytes()
    key = serialization.load_pem_private_key(pemBytes, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise LicenseError("Signing key is not an Ed25519 private key")
    return key


def _loadPublicKey(pem: Optional[bytes] = None) -> Ed25519PublicKey:
    pemBytes = pem or PUBLIC_KEY_PATH.read_bytes()
    key = serialization.load_pem_public_key(pemBytes)
    if not isinstance(key, Ed25519PublicKey):
        raise LicenseError("Verification key is not an Ed25519 public key")
    return key


def _canonicalPayload(licensePayload: Dict[str, Any]) -> bytes:
    """Deterministic serialization that is signed/verified."""
    return json.dumps(licensePayload, sort_keys=True, separators=(",", ":")).encode()


# --------------------------------------------------------------------------- #
# License document
# --------------------------------------------------------------------------- #
@dataclass
class License:
    licenseId: str
    tenantId: str
    tier: str
    maxThroughputGbps: float
    maxSensors: int
    retentionDays: int
    modules: List[str]
    issuedAt: str
    expiresAt: str
    issuanceMode: str = "online"          # online / offline (air-gapped)
    customerName: str = ""
    notes: str = ""
    gracePeriodDays: int = GRACE_PERIOD_DAYS_DEFAULT
    features: Dict[str, Any] = field(default_factory=dict)

    def toPayload(self) -> Dict[str, Any]:
        return {
            "formatVersion": LICENSE_FORMAT_VERSION,
            "licenseId": self.licenseId,
            "tenantId": self.tenantId,
            "tier": self.tier,
            "maxThroughputGbps": self.maxThroughputGbps,
            "maxSensors": self.maxSensors,
            "retentionDays": self.retentionDays,
            "modules": sorted(self.modules),
            "issuedAt": self.issuedAt,
            "expiresAt": self.expiresAt,
            "issuanceMode": self.issuanceMode,
            "customerName": self.customerName,
            "notes": self.notes,
            "gracePeriodDays": self.gracePeriodDays,
            "features": self.features,
        }

    def toSignedDocument(self) -> Dict[str, Any]:
        privateKey = _loadPrivateKey()
        payload = self.toPayload()
        signature = privateKey.sign(_canonicalPayload(payload))
        return {
            "payload": payload,
            "signature": base64.b64encode(signature).decode(),
            "algorithm": "Ed25519",
        }

    @classmethod
    def fromSignedDocument(cls, document: Dict[str, Any]) -> "License":
        payload = document["payload"]
        return cls(
            licenseId=payload["licenseId"],
            tenantId=payload["tenantId"],
            tier=payload["tier"],
            maxThroughputGbps=float(payload["maxThroughputGbps"]),
            maxSensors=int(payload["maxSensors"]),
            retentionDays=int(payload["retentionDays"]),
            modules=list(payload["modules"]),
            issuedAt=payload["issuedAt"],
            expiresAt=payload["expiresAt"],
            issuanceMode=payload.get("issuanceMode", "online"),
            customerName=payload.get("customerName", ""),
            notes=payload.get("notes", ""),
            gracePeriodDays=int(payload.get("gracePeriodDays", GRACE_PERIOD_DAYS_DEFAULT)),
            features=payload.get("features", {}),
        )


def generateLicense(
    tenantId: str,
    tier: str = "professional",
    maxThroughputGbps: float = 10.0,
    maxSensors: int = 25,
    retentionDays: int = 90,
    daysValid: int = 365,
    modules: Optional[List[str]] = None,
    issuanceMode: str = "offline",
    customerName: str = "",
    gracePeriodDays: int = GRACE_PERIOD_DAYS_DEFAULT,
) -> Tuple[License, Dict[str, Any]]:
    """Issue a signed license document (vendor-side operation)."""
    if tier not in ALL_TIERS:
        raise LicenseError(f"Unknown tier: {tier}. Valid: {ALL_TIERS}")
    moduleList = modules or ["core"]
    unknown = [m for m in moduleList if m not in ALL_MODULES]
    if unknown:
        raise LicenseError(f"Unknown modules: {unknown}. Valid: {ALL_MODULES}")

    issued = datetime.now(timezone.utc)
    expires = datetime.fromtimestamp(issued.timestamp() + daysValid * 86400, tz=timezone.utc)
    license_ = License(
        licenseId=f"LIC-{tenantId}-{issued.strftime('%Y%m%d')}-{hashlib.sha1(tenantId.encode()).hexdigest()[:6].upper()}",
        tenantId=tenantId,
        tier=tier,
        maxThroughputGbps=maxThroughputGbps,
        maxSensors=maxSensors,
        retentionDays=retentionDays,
        modules=moduleList,
        issuedAt=issued.isoformat(),
        expiresAt=expires.isoformat(),
        issuanceMode=issuanceMode,
        customerName=customerName,
        gracePeriodDays=gracePeriodDays,
    )
    document = license_.toSignedDocument()
    logger.info("License %s issued for tenant %s (tier=%s)", license_.licenseId, tenantId, tier)
    return license_, document


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def verifyLicenseDocument(
    document: Dict[str, Any],
    publicKeyPem: Optional[bytes] = None,
    strictExpiry: bool = False,
) -> License:
    """
    Verify signature + validity window and return the License.

    Raises:
        LicenseError: on tamper, wrong key, format, or hard expiry.
    """
    try:
        payload = document["payload"]
        signature = base64.b64decode(document["signature"])
    except (KeyError, TypeError) as exc:
        raise LicenseError(f"Malformed license document: {exc}") from exc

    if payload.get("formatVersion") != LICENSE_FORMAT_VERSION:
        raise LicenseError(f"Unsupported license format version: {payload.get('formatVersion')}")

    publicKey = _loadPublicKey(publicKeyPem)
    try:
        publicKey.verify(signature, _canonicalPayload(payload))
    except InvalidSignature as exc:
        raise LicenseError("License signature verification FAILED — document tampered or wrong key") from exc

    license_ = License.fromSignedDocument(document)
    license_.validate(strictExpiry=strictExpiry)
    return license_


def loadAndVerifyLicenseFile(path: Path | str, publicKeyPem: Optional[bytes] = None,
                             strictExpiry: bool = False) -> License:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return verifyLicenseDocument(document, publicKeyPem=publicKeyPem, strictExpiry=strictExpiry)


# Extend the dataclass with behaviour methods (kept separate for readability)
def _license_validate(self: "License", strictExpiry: bool = False) -> None:
    expiresTs = datetime.fromisoformat(self.expiresAt).timestamp()
    now = time.time()
    if now <= expiresTs:
        return
    if strictExpiry:
        raise LicenseError(
            f"License {self.licenseId} expired at {self.expiresAt} (strict mode)"
        )
    graceDeadline = expiresTs + self.gracePeriodDays * 86400
    if now > graceDeadline:
        raise LicenseError(
            f"License {self.licenseId} expired at {self.expiresAt} and the "
            f"{self.gracePeriodDays}-day grace period has ended"
        )
    logger.warning(
        "License %s is expired but within grace period until %s",
        self.licenseId,
        datetime.fromtimestamp(graceDeadline, tz=timezone.utc).isoformat(),
    )


def _license_hasModule(self: "License", module: str) -> bool:
    return module in self.modules


def _license_status(self: "License") -> Dict[str, Any]:
    now = time.time()
    expiresTs = datetime.fromisoformat(self.expiresAt).timestamp()
    expired = now > expiresTs
    inGrace = expired and now <= expiresTs + self.gracePeriodDays * 86400
    return {
        "licenseId": self.licenseId,
        "tenantId": self.tenantId,
        "tier": self.tier,
        "valid": (not expired) or inGrace,
        "expired": expired,
        "inGracePeriod": inGrace,
        "daysRemaining": max(0, int((expiresTs - now) / 86400)),
        "modules": self.modules,
        "issuanceMode": self.issuanceMode,
    }


License.validate = _license_validate          # type: ignore[attr-defined]
License.hasModule = _license_hasModule        # type: ignore[attr-defined]
License.status = _license_status              # type: ignore[attr-defined]


# --------------------------------------------------------------------------- #
# Metering engine
# --------------------------------------------------------------------------- #
class MeteringEngine:
    """
    Tracks licensed-dimension usage and enforces limits against a License.

    Storage: Redis hash (SaaS, tenant-namespaced) or an append-only JSONL
    journal (air-gapped) — both fully offline capable.
    """

    def __init__(self, license_: License, redisClient: Any = None,
                 journalPath: Optional[Path] = None) -> None:
        self.license = license_
        self._redis = redisClient
        self._journalPath = journalPath or (PROJECT_ROOT / "logs" / f"metering_{license_.tenantId}.jsonl")
        self._prefix = f"license:{{{license_.tenantId}}}:metering"
        self._sensors: set = set()
        self._windowBitsThroughput: float = 0.0
        self._windowStart: float = time.time()
        self._journalPath.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def recordThroughput(self, gbps: float, sensorId: str = "") -> None:
        """Accumulate observed throughput for the current 5-minute window."""
        now = time.time()
        if now - self._windowStart >= METERING_WINDOW_SECONDS:
            self._flushWindow()
        self._windowBitsThroughput = max(self._windowBitsThroughput, float(gbps))
        if sensorId:
            self.registerSensor(sensorId)

    def registerSensor(self, sensorId: str) -> bool:
        """Register a sensor; returns False when the license capacity is exceeded."""
        self._sensors.add(sensorId)
        self._persist("sensor_seen", {"sensorId": sensorId})
        if len(self._sensors) > self.license.maxSensors:
            logger.error(
                "Sensor capacity exceeded: %d > %d (license %s)",
                len(self._sensors), self.license.maxSensors, self.license.licenseId,
            )
            return False
        return True

    def enforceThroughput(self) -> None:
        current = self.currentThroughputGbps()
        if current > self.license.maxThroughputGbps:
            raise LicenseError(
                f"Licensed throughput exceeded: {current:.2f} Gbps > "
                f"{self.license.maxThroughputGbps:.2f} Gbps"
            )

    def currentThroughputGbps(self) -> float:
        return self._windowBitsThroughput

    def usage(self) -> Dict[str, Any]:
        return {
            "throughputGbps": {
                "current": round(self.currentThroughputGbps(), 3),
                "licensed": self.license.maxThroughputGbps,
                "utilization": round(
                    self.currentThroughputGbps() / max(self.license.maxThroughputGbps, 1e-9), 3
                ),
            },
            "sensors": {
                "active": len(self._sensors),
                "licensed": self.license.maxSensors,
                "utilization": round(len(self._sensors) / max(self.license.maxSensors, 1), 3),
            },
            "retentionDays": self.license.retentionDays,
            "modules": self.license.modules,
            "license": self.license.status(),
        }

    # ------------------------------------------------------------------ #
    def _flushWindow(self) -> None:
        self._persist("throughput_window", {
            "windowStart": self._windowStart,
            "windowSeconds": METERING_WINDOW_SECONDS,
            "peakGbps": self._windowBitsThroughput,
        })
        self._windowBitsThroughput = 0.0
        self._windowStart = time.time()

    def _persist(self, kind: str, data: Dict[str, Any]) -> None:
        record = {"kind": kind, "ts": time.time(), **data}
        if self._redis is not None:
            try:
                import json as _json
                self._redis.rpush(f"{self._prefix}:journal", _json.dumps(record))
                self._redis.hset(
                    f"{self._prefix}:sensors", data.get("sensorId", "unknown"), time.time()
                )
                return
            except Exception as exc:
                logger.debug("metering redis persist failed: %s", exc)
        try:
            with open(self._journalPath, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        except OSError as exc:
            logger.warning("metering journal write failed: %s", exc)


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Ed25519 license manager")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate and sign a license")
    gen.add_argument("--tenant", required=True)
    gen.add_argument("--tier", default="professional", choices=ALL_TIERS)
    gen.add_argument("--gbps", type=float, default=10.0)
    gen.add_argument("--sensors", type=int, default=25)
    gen.add_argument("--retention", type=int, default=90)
    gen.add_argument("--days", type=int, default=365)
    gen.add_argument("--modules", default="core,pqc_audit,shadow_ai,soar")
    gen.add_argument("--mode", default="offline", choices=["online", "offline"])
    gen.add_argument("--customer", default="")
    gen.add_argument("--out", default="")

    ver = sub.add_parser("verify", help="Verify a signed license file")
    ver.add_argument("--file", required=True)
    ver.add_argument("--strict", action="store_true", help="Fail immediately when expired")

    status = sub.add_parser("status", help="Show license file status")
    status.add_argument("--file", required=True)

    keygen = sub.add_parser("init-keys", help="Create the vendor signing keypair")
    keygen.add_argument("--force", action="store_true")

    args = parser.parse_args()

    if args.command == "init-keys":
        if args.force and PRIVATE_KEY_PATH.exists():
            PRIVATE_KEY_PATH.unlink()
            PUBLIC_KEY_PATH.unlink(missing_ok=True)
        privatePem, publicPem = ensureKeyPair()
        print(f"Private key: {PRIVATE_KEY_PATH}\nPublic key:  {PUBLIC_KEY_PATH}")
        print("Keypair ready." if privatePem else "Keypair missing.")
        return 0

    if args.command == "generate":
        ensureKeyPair()
        license_, document = generateLicense(
            tenantId=args.tenant,
            tier=args.tier,
            maxThroughputGbps=args.gbps,
            maxSensors=args.sensors,
            retentionDays=args.retention,
            daysValid=args.days,
            modules=[m.strip() for m in args.modules.split(",") if m.strip()],
            issuanceMode=args.mode,
            customerName=args.customer,
        )
        outPath = Path(args.out) if args.out else Path(f"{args.tenant}.license.json")
        outPath.write_text(json.dumps(document, indent=2), encoding="utf-8")
        print(f"License {license_.licenseId} written to {outPath}")
        print(json.dumps(license_.status(), indent=2))
        return 0

    if args.command == "verify":
        license_ = loadAndVerifyLicenseFile(args.file, strictExpiry=args.strict)
        print("License signature: VALID")
        print(json.dumps(license_.status(), indent=2))
        return 0

    if args.command == "status":
        license_ = loadAndVerifyLicenseFile(args.file)
        print(json.dumps(license_.status(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    import sys
    sys.exit(_cli())
