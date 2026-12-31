"""
Advanced Encrypted Traffic Fingerprinting Extractor for P22 Enterprise NDR.

Implements without payload decryption:
- JA4  (TLS ClientHello fingerprint)
- JA4S (TLS ServerHello fingerprint)
- JA4H (HTTP/2 & HTTP header fingerprint)
- QUIC / HTTP3 metadata extraction
- X.509 Certificate anomaly checks (self-signed, expired, rare issuer, SNI mismatch)
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


COMMON_TRUSTED_ISSUERS = {
    "let's encrypt",
    "digicert",
    "sectigo",
    "globalsign",
    "amazon",
    "google trust services",
    "entrust",
    "comodo",
    "cloudflare",
}

WEAK_CIPHER_SUITES = {"0004", "0005", "000a", "002f", "0035", "c011", "c012"}
WEAK_SIG_ALGORITHMS = {"md5", "sha1", "md5withrsaencryption", "sha1withrsaencryption"}


@dataclass
class TLSFingerprintResult:
    """Structured fingerprint and anomaly output for a single encrypted flow."""

    ja4: Optional[str] = None
    ja4s: Optional[str] = None
    ja4h: Optional[str] = None
    is_quic: bool = False
    quic_version: Optional[str] = None
    quic_0rtt: bool = False
    cert_anomalies: List[str] = field(default_factory=list)
    cert_risk_score: float = 0.0
    tls_risk_score: float = 0.0
    threat_intel_match: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ja4": self.ja4,
            "ja4s": self.ja4s,
            "ja4h": self.ja4h,
            "is_quic": self.is_quic,
            "quic_version": self.quic_version,
            "quic_0rtt": self.quic_0rtt,
            "cert_anomalies": self.cert_anomalies,
            "cert_risk_score": round(self.cert_risk_score, 4),
            "tls_risk_score": round(self.tls_risk_score, 4),
            "threat_intel_match": self.threat_intel_match,
        }


class TLSFingerprintExtractor:
    """Extracts JA4/JA4S/JA4H, QUIC/HTTP3, and X.509 certificate anomalies."""

    def __init__(self, known_malicious_ja4: Optional[Dict[str, str]] = None) -> None:
        self.known_malicious_ja4: Dict[str, str] = known_malicious_ja4 or {
            "t13d1516h2_8daaf6152771_e5627efa2ab1": "CobaltStrike-TLS-Default",
            "t12d131200_c02f_a1b2c3d4e5f6": "Sliver-C2-TLS12",
            "t13d171500_8daaf6152771_b0da82dd1658": "Metasploit-Meterpreter-TLS",
        }

    @staticmethod
    def _hash12(values: List[str]) -> str:
        if not values:
            return "000000000000"
        canonical = ",".join(sorted(str(v).lower() for v in values))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _tls_ver_code(version: Any) -> str:
        mapping = {
            "TLSv1.3": "13", "TLS 1.3": "13", "0x0304": "13", "1.3": "13",
            "TLSv1.2": "12", "TLS 1.2": "12", "0x0303": "12", "1.2": "12",
            "TLSv1.1": "11", "0x0302": "11", "1.1": "11",
            "TLSv1.0": "10", "0x0301": "10", "1.0": "10",
            "QUICv1": "q1",
        }
        return mapping.get(str(version), "00")

    def compute_ja4(self, tls_info: Dict[str, Any]) -> str:
        """Compute JA4 client TLS fingerprint."""
        proto = "q" if tls_info.get("is_quic") or str(tls_info.get("protocol", "")).upper() == "QUIC" else "t"
        ver = self._tls_ver_code(tls_info.get("tls_version", "TLSv1.3"))
        sni = "d" if tls_info.get("sni") else "i"
        ciphers = [str(c).lower() for c in tls_info.get("cipher_suites", []) if str(c).lower() not in {"0a0a", "1a1a"}]
        exts = [str(e).lower() for e in tls_info.get("extensions", [])]
        alpn = str(tls_info.get("alpn", "00"))[:2].ljust(2, "0")
        return f"{proto}{ver}{sni}{min(len(ciphers), 99):02d}{min(len(exts), 99):02d}_{alpn}_{self._hash12(ciphers)}_{self._hash12(exts)}"

    def compute_ja4s(self, tls_info: Dict[str, Any]) -> str:
        """Compute JA4S server TLS fingerprint."""
        proto = "q" if tls_info.get("is_quic") or str(tls_info.get("protocol", "")).upper() == "QUIC" else "t"
        ver = self._tls_ver_code(tls_info.get("tls_version", "TLSv1.3"))
        exts = [str(e).lower() for e in tls_info.get("server_extensions", tls_info.get("extensions", []))]
        alpn = str(tls_info.get("alpn", "00"))[:2].ljust(2, "0")
        cipher = str(tls_info.get("selected_cipher", "0000")).lower()[:4].ljust(4, "0")
        return f"{proto}{ver}{min(len(exts), 99):02d}_{alpn}_{cipher}_{self._hash12(exts)}"

    def compute_ja4h(self, http_info: Dict[str, Any]) -> str:
        """Compute JA4H HTTP client header fingerprint: {method2}{ver2}{cookie}{ref}{hdr_cnt:02d}_{lang4}_{hdr_hash}."""
        method = str(http_info.get("method", "GE")).lower()[:2].ljust(2, "0")
        ver = str(http_info.get("http_version", "20")).replace(".", "")[:2].ljust(2, "0")
        has_cookie = "c" if http_info.get("has_cookie") else "n"
        has_referer = "r" if http_info.get("has_referer") else "n"
        headers = [str(h).lower() for h in http_info.get("headers", [])]
        lang = str(http_info.get("accept_language", "0000")).lower().replace("-", "")[:4].ljust(4, "0")
        return f"{method}{ver}{has_cookie}{has_referer}{min(len(headers), 99):02d}_{lang}_{self._hash12(headers)}"

    def check_certificate(self, cert_info: Optional[Dict[str, Any]], now_ts: Optional[float] = None) -> Tuple[float, List[str]]:
        """Check X.509 certificate metadata for enterprise anomalies."""
        if not cert_info:
            return 0.0, []

        now_ts = now_ts or time.time()
        anomalies: List[str] = []
        risk = 0.0

        if cert_info.get("self_signed", False):
            anomalies.append("self_signed_cert")
            risk += 0.35

        not_after = cert_info.get("not_after_ts")
        not_before = cert_info.get("not_before_ts")
        if not_after is not None and float(not_after) < now_ts:
            anomalies.append("expired_cert")
            risk += 0.40
        if not_before is not None and float(not_before) > now_ts:
            anomalies.append("not_yet_valid_cert")
            risk += 0.35

        issuer = str(cert_info.get("issuer", "")).lower()
        if issuer and not any(trusted in issuer for trusted in COMMON_TRUSTED_ISSUERS):
            anomalies.append("rare_or_untrusted_issuer")
            risk += 0.20

        if cert_info.get("sni_mismatch", False):
            anomalies.append("sni_san_mismatch")
            risk += 0.45

        sig_alg = str(cert_info.get("signature_algorithm", "")).lower()
        if any(w in sig_alg for w in WEAK_SIG_ALGORITHMS):
            anomalies.append(f"weak_sig_alg:{sig_alg}")
            risk += 0.30

        return min(1.0, risk), anomalies

    def extract_flow(self, flow: Dict[str, Any]) -> TLSFingerprintResult:
        """Extract JA4/JA4S/JA4H, QUIC/HTTP3, and X.509 anomalies from a flow dict."""
        tls_info = flow.get("tls_info") or {}
        http_info = flow.get("http_info") or {}
        cert_info = flow.get("cert_info") or tls_info.get("cert_info")
        quic_info = flow.get("quic_info") or {}

        proto = str(flow.get("protocol", "")).upper()
        dst_port = int(flow.get("dst_port", 0) or 0)
        is_quic = bool(tls_info.get("is_quic") or quic_info or proto == "QUIC" or (proto == "UDP" and dst_port == 443))
        quic_version = quic_info.get("version") or tls_info.get("quic_version") or ("QUICv1" if is_quic else None)
        quic_0rtt = bool(quic_info.get("zero_rtt", False))

        ja4 = None
        ja4s = None
        ja4h = self.compute_ja4h(http_info) if http_info else None
        tls_risk = 0.0
        threat_match = None

        if tls_info or dst_port in (443, 8443, 993, 995, 465):
            merged = dict(tls_info)
            if is_quic:
                merged["is_quic"] = True
            ja4 = self.compute_ja4(merged)
            ja4s = self.compute_ja4s(merged)

            if ja4 in self.known_malicious_ja4:
                threat_match = self.known_malicious_ja4[ja4]
                tls_risk += 0.85

            if dst_port == 443 and tls_info and not tls_info.get("sni"):
                tls_risk += 0.25

            if self._tls_ver_code(tls_info.get("tls_version", "TLSv1.3")) in ("10", "11"):
                tls_risk += 0.25

            offered = {str(c).lower() for c in tls_info.get("cipher_suites", [])}
            if offered & WEAK_CIPHER_SUITES:
                tls_risk += 0.25

        cert_risk, cert_anomalies = self.check_certificate(cert_info)
        combined_risk = min(1.0, max(tls_risk, cert_risk))

        return TLSFingerprintResult(
            ja4=ja4,
            ja4s=ja4s,
            ja4h=ja4h,
            is_quic=is_quic,
            quic_version=quic_version,
            quic_0rtt=quic_0rtt,
            cert_anomalies=cert_anomalies,
            cert_risk_score=cert_risk,
            tls_risk_score=combined_risk,
            threat_intel_match=threat_match,
        )

    def extract_dataframe_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized DataFrame feature extraction for ML pipeline integration."""
        n = len(df)
        is_quic = np.zeros(n, dtype=np.float32)
        tls_risk = np.zeros(n, dtype=np.float32)

        if "protocol" in df.columns and "dst_port" in df.columns:
            proto = df["protocol"].astype(str).str.upper()
            port = pd.to_numeric(df["dst_port"], errors="coerce").fillna(0)
            is_quic = ((proto == "QUIC") | ((proto == "UDP") & (port == 443))).astype(np.float32).values

        if "self_signed" in df.columns:
            tls_risk += df["self_signed"].fillna(False).astype(bool).astype(np.float32).values * 0.35

        return pd.DataFrame(
            {
                "tls_fp_is_quic": is_quic,
                "tls_fp_risk_score": np.clip(tls_risk, 0.0, 1.0),
            },
            index=df.index,
        )
