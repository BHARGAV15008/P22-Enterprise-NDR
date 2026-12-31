"""Encrypted Audit package — next-gen encrypted traffic & cryptography analysis.

Extends the existing TLS entropy analysis with JA4-family fingerprinting,
QUIC/ECH behavioral profiling and a passive cryptographic / PQC posture audit.
"""

from encryptedTrafficIDS.features.encryptedAudit.ja4Fingerprinter import (
    JA4Fingerprinter,
    JA4Result,
    KNOWN_MALICIOUS_JA4,
)
from encryptedTrafficIDS.features.encryptedAudit.quicEchProfiler import (
    BurstSignature,
    QuicEchProfiler,
    QuicProfile,
)
from encryptedTrafficIDS.features.encryptedAudit.cryptoPostureAuditor import (
    CryptoPostureAuditor,
    HostCryptoPosture,
)

__all__ = [
    "JA4Fingerprinter",
    "JA4Result",
    "KNOWN_MALICIOUS_JA4",
    "BurstSignature",
    "QuicEchProfiler",
    "QuicProfile",
    "CryptoPostureAuditor",
    "HostCryptoPosture",
]
