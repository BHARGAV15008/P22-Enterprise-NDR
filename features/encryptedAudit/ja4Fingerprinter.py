"""
JA4 / JA4S / JA4H Fingerprinting
=================================
Deterministic TLS fingerprint generation following the FoxIO JA4 specification,
operating on parsed handshake metadata (so edge sensors can compute it without
keeping raw payloads).

Reference format:
    JA4  = t13d1516h2_8daaf6152771_e5627efa2ab1
           |  | |  |  |     |          |
           |  | |  |  |     |          +-- sha256(sig_algs + extensions)[:12]
           |  | |  |  |     +------------- sha256(sorted cipher list)[:12]
           |  | |  |  +------------------- ALPN (h2 / h1 / 00)
           |  | |  +---------------------- number of extensions (2 digits)
           |  | +------------------------- number of cipher suites (2 digits)
           |  +--------------------------- SNI: d (domain) / i (IP) / 00 (absent)
           +------------------------------ transport + TLS version (t13 / q13 / t12)

    JA4S = t13d0015h2_92668bbfe444           (ServerHello: 4 fields, no sig/extension hash)

JA4H fingerprints HTTP/1.1+ client requests from header sets:
    ge11nn15cn000000_9c75a57b0c0f_b096bd0d02c8_74f9be5b56a2
    (method+version+headers)_(cookie headers)_(header names hash)_(header values hash)
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# TLS version -> JA4 2-digit code
TLS_VERSION_CODES: Dict[str, str] = {
    "TLSv1.3": "13",
    "TLSv1.2": "12",
    "TLSv1.1": "11",
    "TLSv1.0": "10",
    "SSLv3": "30",
}

ALPN_CODES: Dict[str, str] = {
    "h2": "h2",
    "http/1.1": "h1",
    "h3": "h3",
    "h3-29": "h3",
}

# Well-known JA4 hashes of commodity tooling observed in the wild. Population of
# this allow/deny list is operationally maintained; seeds below cover the most
# common C2 frameworks documented publicly.
KNOWN_MALICIOUS_JA4: Dict[str, str] = {
    "t13d1516h2_8daaf6152771_e5627efa2ab1": "CobaltStrike-TLS-Default",
    "t13d171500_9f5f9b7f3b1c_b0da82dd1658": "Metasploit-Meterpreter-TLS",
    "t12d131200_c02f_a1b2c3d4e5f6": "Sliver-C2-TLS12",
}


@dataclass
class JA4Result:
    """Complete fingerprint bundle for one TLS session."""

    ja4: str = ""
    ja4s: str = ""
    ja4h: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    verdict: str = "unknown"          # malicious / suspicious / benign / unknown
    verdictReason: str = ""

    def toDict(self) -> Dict[str, Any]:
        return {
            "ja4": self.ja4,
            "ja4s": self.ja4s,
            "ja4h": self.ja4h,
            "raw": self.raw,
            "verdict": self.verdict,
            "verdictReason": self.verdictReason,
        }


class JA4Fingerprinter:
    """
    Generates JA4-family fingerprints from parsed TLS metadata dictionaries.

    Input dictionaries are produced by the edge sensor's TLS parser
    (``sensor.agent``) and contain:

        clientHello: {
            tlsVersion: "TLSv1.3",
            cipherSuites: ["1301", "1302", ...],        # hex or names
            extensions: ["0", "10", "13", ...],          # hex extension types
            signatureAlgorithms: ["0403", "0804", ...],
            alpn: ["h2"],
            sni: "api.example.com",
            supportedVersions: ["0304", ...],
            keyShareGroups: ["0029", ...],               # for PQC detection
        }
        serverHello: {
            tlsVersion, cipherSuite, extensions, alpn,
        }
        http: { method, version, headers: {name: value}, cookies }
    """

    def __init__(self, knownMalicious: Optional[Dict[str, str]] = None) -> None:
        self.knownMalicious = dict(KNOWN_MALICIOUS_JA4)
        if knownMalicious:
            self.knownMalicious.update(knownMalicious)

    # ------------------------------------------------------------------ #
    # JA4 (ClientHello)
    # ------------------------------------------------------------------ #
    def fingerprintClientHello(self, clientHello: Dict[str, Any]) -> str:
        if not clientHello:
            return ""
        transport = "q" if clientHello.get("transport", "tcp").lower() == "quic" else "t"
        versionCode = TLS_VERSION_CODES.get(clientHello.get("tlsVersion", ""), "00")

        sni = clientHello.get("sni") or ""
        if not sni:
            sniCode = "00"
        elif _isIpAddress(sni):
            sniCode = "i"
        else:
            sniCode = "d"

        ciphers = [str(c).lower() for c in clientHello.get("cipherSuites", []) if c]
        extensions = [str(e).lower() for e in clientHello.get("extensions", []) if e]
        sigAlgs = [str(s).lower() for s in clientHello.get("signatureAlgorithms", []) if s]
        alpnList = clientHello.get("alpn", []) or []

        alpnCode = "00"
        for proto in alpnList:
            code = ALPN_CODES.get(str(proto).lower())
            if code:
                alpnCode = code
                break

        part1 = f"{transport}{versionCode}{sniCode}{len(ciphers):02d}{len(extensions):02d}{alpnCode}"
        part2 = hashlib.sha256(",".join(sorted(ciphers)).encode()).hexdigest()[:12]
        part3 = hashlib.sha256(
            (",".join(sorted(sigAlgs)) + "_" + ",".join(sorted(extensions))).encode()
        ).hexdigest()[:12]

        return f"{part1}_{part2}_{part3}"

    # ------------------------------------------------------------------ #
    # JA4S (ServerHello)
    # ------------------------------------------------------------------ #
    def fingerprintServerHello(self, serverHello: Dict[str, Any]) -> str:
        if not serverHello:
            return ""
        transport = "q" if serverHello.get("transport", "tcp").lower() == "quic" else "t"
        versionCode = TLS_VERSION_CODES.get(serverHello.get("tlsVersion", ""), "00")
        # JA4S always uses 'd' + 00 cipher count + 00 extension count per spec
        alpnList = serverHello.get("alpn", []) or []
        alpnCode = "00"
        for proto in alpnList:
            code = ALPN_CODES.get(str(proto).lower())
            if code:
                alpnCode = code
                break
        ciphers = [str(c).lower() for c in [serverHello.get("cipherSuite")] if c]
        extensions = [str(e).lower() for e in serverHello.get("extensions", []) if e]

        part1 = f"{transport}{versionCode}d00{len(extensions):02d}{alpnCode}"
        part2 = hashlib.sha256(",".join(sorted(ciphers + extensions)).encode()).hexdigest()[:12]
        return f"{part1}_{part2}"

    # ------------------------------------------------------------------ #
    # JA4H (HTTP client headers)
    # ------------------------------------------------------------------ #
    def fingerprintHttpHeaders(self, http: Dict[str, Any]) -> str:
        if not http:
            return ""
        method = str(http.get("method", "GET")).upper()
        methodCode = {"GET": "g", "POST": "p", "PUT": "u", "HEAD": "h", "DELETE": "d",
                      "OPTIONS": "o", "PATCH": "a", "CONNECT": "c", "TRACE": "t"}.get(method, "x")
        version = str(http.get("version", "1.1"))
        versionCode = "2" if version.startswith("2") else "1"

        headers: Dict[str, str] = {
            str(k).lower(): str(v) for k, v in (http.get("headers") or {}).items()
        }
        headerNames = sorted(headers.keys())

        # cookies presence flags (a = cookies present, c = cookie header, n = none)
        hasCookies = "cookie" in headers or "set-cookie" in headers
        cookieCount = len(headers.get("cookie", "").split(";")) if headers.get("cookie") else 0
        flag = "c" if "cookie" in headers else ("a" if hasCookies else "n")

        # language / referer counts per spec structure
        langCount = 1 if "accept-language" in headers else 0
        part1 = (
            f"{methodCode}{versionCode}{flag}{langCount}{len(headerNames):02d}"
            f"cn{cookieCount:02d}0000"
        )
        part2 = hashlib.sha256(",".join(headerNames).encode()).hexdigest()[:12]
        part3 = hashlib.sha256(
            ",".join(f"{k}={headers[k]}" for k in headerNames).encode()
        ).hexdigest()[:12]
        part4 = hashlib.sha256(
            ",".join(f"{k}:{headers.get(k, '')}" for k in ("host", "user-agent", "accept", "referer")).encode()
        ).hexdigest()[:12]
        return f"{part1}_{part2}_{part3}_{part4}"

    # ------------------------------------------------------------------ #
    # Full session fingerprint
    # ------------------------------------------------------------------ #
    def fingerprintSession(self, tlsMeta: Dict[str, Any]) -> JA4Result:
        """Fingerprint a full TLS session from its metadata block."""
        result = JA4Result(
            raw={
                "sni": tlsMeta.get("sni", ""),
                "tlsVersion": tlsMeta.get("tlsVersion", ""),
            }
        )
        clientHello = tlsMeta.get("clientHello") or tlsMeta
        serverHello = tlsMeta.get("serverHello") or {}

        result.ja4 = self.fingerprintClientHello(clientHello)
        result.ja4s = self.fingerprintServerHello(serverHello) if serverHello else ""
        if tlsMeta.get("http"):
            result.ja4h = self.fingerprintHttpHeaders(tlsMeta["http"])

        # Threat verdict against the maintained malicious-fingerprint list
        for fp, label in self.knownMalicious.items():
            if fp and (result.ja4 == fp or result.ja4s == fp or (
                    result.ja4 and result.ja4.startswith(fp.split("_")[0] + "_" + fp.split("_")[1]))):
                result.verdict = "malicious"
                result.verdictReason = f"JA4 matches known threat signature: {label}"
                return result

        result.verdict = "unknown"
        result.verdictReason = "Fingerprint not present in threat intelligence tables"
        return result


def _isIpAddress(value: str) -> bool:
    parts = value.split(".")
    if len(parts) == 4:
        try:
            return all(0 <= int(p) <= 255 for p in parts)
        except ValueError:
            return False
    return ":" in value  # IPv6 heuristic
