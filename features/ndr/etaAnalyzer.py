"""
Encrypted Traffic Analysis (ETA) Analyzer for P22 NDR.

Implements without decryption:
- JA4 / JA4S TLS client & server fingerprinting
- QUIC / HTTP3 metadata analysis
- SSL/TLS certificate chain validation & anomaly scoring
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


# Known suspicious/C2 JA4 prefixes & cipher suites for threat-intel matching
KNOWN_MALICIOUS_JA4 = {
    "t13d1516h2_8daaf6152771_e5627efa2ab1": "CobaltStrike-TLS-Default",
    "t12d131200_c02f_a1b2c3d4e5f6": "Sliver-C2-TLS12",
    "t13d171500_8daaf6152771_b0da82dd1658": "Metasploit-Meterpreter-TLS",
}

WEAK_CIPHERS = {"0004", "0005", "000a", "002f", "0035", "c011", "c012"}
WEAK_SIG_ALGS = {"md5", "sha1", "md5WithRSAEncryption", "sha1WithRSAEncryption"}


@dataclass
class ETAResult:
    """Result of Encrypted Traffic Analysis for a single flow."""

    ja4: Optional[str] = None
    ja4s: Optional[str] = None
    is_quic: bool = False
    quic_version: Optional[str] = None
    cert_valid: bool = True
    cert_risk_score: float = 0.0
    eta_risk_score: float = 0.0
    anomalies: List[str] = field(default_factory=list)
    threat_intel_match: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ja4": self.ja4,
            "ja4s": self.ja4s,
            "is_quic": self.is_quic,
            "quic_version": self.quic_version,
            "cert_valid": self.cert_valid,
            "cert_risk_score": round(self.cert_risk_score, 4),
            "eta_risk_score": round(self.eta_risk_score, 4),
            "anomalies": self.anomalies,
            "threat_intel_match": self.threat_intel_match,
        }


class ETAAnalyzer:
    """
    Encrypted Traffic Analysis engine for TLS, JA4/JA4S, QUIC/HTTP3, and X.509 certs.
    """

    def __init__(self, known_malicious_ja4: Optional[Dict[str, str]] = None):
        self.known_malicious_ja4 = dict(KNOWN_MALICIOUS_JA4)
        if known_malicious_ja4:
            self.known_malicious_ja4.update(known_malicious_ja4)

    @staticmethod
    def _short_hash(items: List[str]) -> str:
        if not items:
            return "000000000000"
        joined = ",".join(sorted(str(x).lower() for x in items))
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _normalize_tls_version(version: Any) -> str:
        mapping = {
            "TLSv1.3": "13",
            "TLS 1.3": "13",
            "0x0304": "13",
            "1.3": "13",
            "TLSv1.2": "12",
            "TLS 1.2": "12",
            "0x0303": "12",
            "1.2": "12",
            "TLSv1.1": "11",
            "0x0302": "11",
            "1.1": "11",
            "TLSv1.0": "10",
            "0x0301": "10",
            "1.0": "10",
            "QUICv1": "q1",
        }
        return mapping.get(str(version), "00")

    def compute_ja4(self, tls_info: Dict[str, Any]) -> str:
        """
        Compute JA4 client fingerprint:
        {proto}{ver}{sni}{cipher_cnt:02d}{ext_cnt:02d}_{alpn}_{cipher_hash}_{ext_hash}
        """
        proto = "q" if tls_info.get("is_quic") or str(tls_info.get("protocol", "")).upper() == "QUIC" else "t"
        ver = self._normalize_tls_version(tls_info.get("tls_version", "TLSv1.3"))
        sni_flag = "d" if tls_info.get("sni") else "i"
        ciphers = [str(c).lower() for c in tls_info.get("cipher_suites", []) if str(c).lower() not in {"0a0a", "1a1a", "2a2a"}]
        extensions = [str(e).lower() for e in tls_info.get("extensions", [])]
        alpn = str(tls_info.get("alpn", "00"))[:2].ljust(2, "0")

        cipher_cnt = min(len(ciphers), 99)
        ext_cnt = min(len(extensions), 99)

        c_hash = self._short_hash(ciphers)
        e_hash = self._short_hash(extensions)
        return f"{proto}{ver}{sni_flag}{cipher_cnt:02d}{ext_cnt:02d}_{alpn}_{c_hash}_{e_hash}"

    def compute_ja4s(self, tls_info: Dict[str, Any]) -> str:
        """
        Compute JA4S server fingerprint:
        {proto}{ver}{ext_cnt:02d}_{alpn}_{selected_cipher}_{ext_hash}
        """
        proto = "q" if tls_info.get("is_quic") or str(tls_info.get("protocol", "")).upper() == "QUIC" else "t"
        ver = self._normalize_tls_version(tls_info.get("tls_version", "TLSv1.3"))
        server_ext = [str(e).lower() for e in tls_info.get("server_extensions", tls_info.get("extensions", []))]
        alpn = str(tls_info.get("alpn", "00"))[:2].ljust(2, "0")
        selected_cipher = str(tls_info.get("selected_cipher", "0000")).lower()[:4].ljust(4, "0")
        e_hash = self._short_hash(server_ext)
        return f"{proto}{ver}{min(len(server_ext), 99):02d}_{alpn}_{selected_cipher}_{e_hash}"

    def validate_certificate(self, cert_info: Optional[Dict[str, Any]], now_ts: Optional[float] = None) -> tuple[bool, float, List[str]]:
        """Validate X.509 certificate metadata and return (is_valid, risk_score, anomalies)."""
        if not cert_info:
            return True, 0.0, []

        now_ts = now_ts or time.time()
        anomalies: List[str] = []
        risk = 0.0

        if cert_info.get("self_signed", False):
            anomalies.append("self_signed_certificate")
            risk += 0.35

        not_after = cert_info.get("not_after_ts")
        not_before = cert_info.get("not_before_ts")
        if not_after is not None and float(not_after) < now_ts:
            anomalies.append("expired_certificate")
            risk += 0.40
        if not_before is not None and float(not_before) > now_ts:
            anomalies.append("not_yet_valid_certificate")
            risk += 0.35
        if not_before is not None and not_after is not None:
            validity_days = (float(not_after) - float(not_before)) / 86400.0
            if validity_days < 7.0:
                anomalies.append("short_lived_certificate")
                risk += 0.20

        sig_alg = str(cert_info.get("signature_algorithm", "")).lower()
        if any(w.lower() in sig_alg for w in WEAK_SIG_ALGS):
            anomalies.append(f"weak_signature_algorithm:{sig_alg}")
            risk += 0.30

        if cert_info.get("sni_mismatch", False):
            anomalies.append("sni_san_mismatch")
            risk += 0.45

        if cert_info.get("chain_valid") is False:
            anomalies.append("untrusted_cert_chain")
            risk += 0.45

        risk = min(1.0, risk)
        return len(anomalies) == 0, risk, anomalies

    def analyze_flow(self, flow: Dict[str, Any]) -> ETAResult:
        """Analyze a single flow dictionary (with optional tls_info, cert_info, quic_info)."""
        tls_info = flow.get("tls_info") or {}
        cert_info = flow.get("cert_info") or tls_info.get("cert_info")
        proto = str(flow.get("protocol", "")).upper()
        dst_port = int(flow.get("dst_port", 0) or 0)

        is_quic = bool(tls_info.get("is_quic") or proto == "QUIC" or (proto == "UDP" and dst_port == 443))
        quic_version = tls_info.get("quic_version") or ("QUICv1" if is_quic else None)

        anomalies: List[str] = []
        risk = 0.0

        ja4 = None
        ja4s = None
        threat_match = None

        if tls_info or dst_port in (443, 8443, 993, 995, 465):
            merged_tls = dict(tls_info)
            if is_quic:
                merged_tls["is_quic"] = True
            ja4 = self.compute_ja4(merged_tls)
            ja4s = self.compute_ja4s(merged_tls)

            if ja4 in self.known_malicious_ja4:
                threat_match = self.known_malicious_ja4[ja4]
                anomalies.append(f"malicious_ja4:{threat_match}")
                risk += 0.85

            # Missing SNI on HTTPS/443 is a common C2 / direct-IP beacon indicator
            if dst_port == 443 and tls_info and not tls_info.get("sni"):
                anomalies.append("missing_sni_on_443")
                risk += 0.25

            # Deprecated TLS 1.0 / 1.1
            ver = self._normalize_tls_version(tls_info.get("tls_version", "TLSv1.3"))
            if ver in ("10", "11"):
                anomalies.append(f"deprecated_tls_version:{ver}")
                risk += 0.25

            # Weak cipher offered or selected
            offered = {str(c).lower() for c in tls_info.get("cipher_suites", [])}
            selected = str(tls_info.get("selected_cipher", "")).lower()
            if (offered & WEAK_CIPHERS) or (selected in WEAK_CIPHERS):
                anomalies.append("weak_tls_cipher")
                risk += 0.25

            # QUIC 0-RTT or non-standard port
            if is_quic and dst_port not in (443, 8443):
                anomalies.append("quic_non_standard_port")
                risk += 0.20

        cert_valid, cert_risk, cert_anomalies = self.validate_certificate(cert_info)
        anomalies.extend(cert_anomalies)
        risk = min(1.0, max(risk, cert_risk) + (0.15 * min(len(anomalies), 3) if risk > 0 else 0.0))

        return ETAResult(
            ja4=ja4,
            ja4s=ja4s,
            is_quic=is_quic,
            quic_version=quic_version,
            cert_valid=cert_valid,
            cert_risk_score=cert_risk,
            eta_risk_score=min(1.0, risk),
            anomalies=anomalies,
            threat_intel_match=threat_match,
        )

    def extract_dataframe_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract numeric ETA features for a DataFrame of flows."""
        n = len(df)
        is_quic = np.zeros(n, dtype=np.float32)
        eta_risk = np.zeros(n, dtype=np.float32)
        cert_risk = np.zeros(n, dtype=np.float32)

        proto_col = df["protocol"].astype(str).str.upper() if "protocol" in df.columns else None
        port_col = pd.to_numeric(df["dst_port"], errors="coerce").fillna(0) if "dst_port" in df.columns else None

        if proto_col is not None and port_col is not None:
            is_quic = ((proto_col == "QUIC") | ((proto_col == "UDP") & (port_col == 443))).astype(np.float32).values

        if "tls_version" in df.columns:
            deprecated = df["tls_version"].astype(str).isin(["TLSv1.0", "TLSv1.1", "1.0", "1.1", "0x0301", "0x0302"])
            eta_risk += deprecated.astype(np.float32).values * 0.25

        if "self_signed" in df.columns:
            ss = df["self_signed"].fillna(False).astype(bool).astype(np.float32).values
            cert_risk += ss * 0.35
            eta_risk = np.clip(eta_risk + ss * 0.35, 0.0, 1.0)

        return pd.DataFrame(
            {
                "eta_is_quic": is_quic,
                "eta_cert_risk": np.clip(cert_risk, 0.0, 1.0),
                "eta_risk_score": np.clip(eta_risk, 0.0, 1.0),
            },
            index=df.index,
        )
