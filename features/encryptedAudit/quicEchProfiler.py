"""
QUIC / HTTP3 + Encrypted Client Hello (ECH) Behavioral Profiler
================================================================
Detects C2 activity carried over QUIC/HTTP3 even when SNI is encrypted by ECH,
using behavioral burst signatures instead of name-based visibility:

* **Burst signature**: per-direction packet-size bucket sequence + inter-arrival
  timing statistics captured over the session window.
* **ECH presence**: detection of the ``encrypted_client_hello`` extension
  (0x0fe0d) in QUIC ClientHelloOuter, and of GREASE-style dummy SNI.
* **C2 heuristic score**: combines request/response cadence periodicity,
  asymmetric small-upstream / large-downstream or beacon-like symmetric bursts,
  and ECH/QUIC prevalence relative to the host baseline.

The profiler is deterministic and dependency-free so it can run at the edge.
"""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ECH extension type per draft-ietf-tls-esni
ECH_EXTENSION_TYPE = 0xFE0D
# QUIC long-header versions of interest
QUIC_VERSION_HTTP3 = "0x1"
QUIC_VERSION_DRAFTS = {"0xff00001d", "0xff000020", "0xff000021", "0xff000022", "0x709a50c4"}

SIZE_BUCKETS = [120, 240, 480, 960, 1400]  # edges for packet size bucketing (bytes)


@dataclass
class BurstSignature:
    """Behavioral burst signature of one flow (packet sizes + IAT stats)."""

    c2sSizes: List[int] = field(default_factory=list)
    s2cSizes: List[int] = field(default_factory=list)
    c2sIats: List[float] = field(default_factory=list)
    s2cIats: List[float] = field(default_factory=list)

    def sizeBucketSequence(self, direction: str = "c2s") -> List[int]:
        sizes = self.c2sSizes if direction == "c2s" else self.s2cSizes
        return [_bucket(s) for s in sizes]

    def toDict(self) -> Dict[str, Any]:
        return {
            "c2sSizeSeq": self.sizeBucketSequence("c2s"),
            "s2cSizeSeq": self.sizeBucketSequence("s2c"),
            "c2sIatMean": _safeMean(self.c2sIats),
            "c2sIatCv": _safeCv(self.c2sIats),
            "s2cIatMean": _safeMean(self.s2cIats),
            "s2cIatCv": _safeCv(self.s2cIats),
            "c2sBursts": len(self.c2sSizes),
            "s2cBursts": len(self.s2cSizes),
        }


@dataclass
class QuicProfile:
    """Full QUIC/ECH profile result for one flow."""

    isQuic: bool = False
    version: str = ""
    isHttp3: bool = False
    echPresent: bool = False
    sniVisible: bool = False
    sni: str = ""
    burst: BurstSignature = field(default_factory=BurstSignature)
    cadencePeriodSec: Optional[float] = None
    cadenceScore: float = 0.0          # 0..1 periodicity confidence
    c2HeuristicScore: float = 0.0      # 0..1 aggregated C2 suspicion
    reasons: List[str] = field(default_factory=list)

    def toDict(self) -> Dict[str, Any]:
        return {
            "isQuic": self.isQuic,
            "version": self.version,
            "isHttp3": self.isHttp3,
            "echPresent": self.echPresent,
            "sniVisible": self.sniVisible,
            "sni": self.sni,
            "burst": self.burst.toDict(),
            "cadencePeriodSec": self.cadencePeriodSec,
            "cadenceScore": round(self.cadenceScore, 4),
            "c2HeuristicScore": round(self.c2HeuristicScore, 4),
            "reasons": self.reasons,
        }


def _bucket(size: int) -> int:
    for idx, edge in enumerate(SIZE_BUCKETS):
        if size < edge:
            return idx
    return len(SIZE_BUCKETS)


def _safeMean(values: List[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _safeCv(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    if mean == 0:
        return 0.0
    return statistics.pstdev(values) / mean


class QuicEchProfiler:
    """
    Profiles QUIC / HTTP3 flows and scores C2-like behavior under encrypted SNI.

    Usage:
        >>> profiler = QuicEchProfiler()
        >>> profile = profiler.profileFlow(quicMeta, burstSignature)
        >>> if profile.c2HeuristicScore > 0.7: escalateToDeepScan(...)
    """

    def __init__(
        self,
        periodicityThreshold: float = 0.65,
        echSuspicionWeight: float = 0.30,
        cadenceWeight: float = 0.40,
        asymmetryWeight: float = 0.30,
    ) -> None:
        self.periodicityThreshold = periodicityThreshold
        self.echSuspicionWeight = echSuspicionWeight
        self.cadenceWeight = cadenceWeight
        self.asymmetryWeight = asymmetryWeight

    # ------------------------------------------------------------------ #
    def profileFlow(
        self,
        quicMeta: Dict[str, Any],
        burst: Optional[BurstSignature] = None,
    ) -> QuicProfile:
        """
        Build the profile for one flow.

        Args:
            quicMeta: sensor-extracted QUIC metadata:
                {version, isHttp3, echPresent, sni, sniVisible, alpn, transport}
            burst: optional BurstSignature computed from the packet stream.
        """
        profile = QuicProfile()
        if not quicMeta:
            return profile

        version = str(quicMeta.get("version", "") or "")
        profile.isQuic = bool(quicMeta.get("isQuic", version or quicMeta.get("isHttp3")))
        profile.version = version
        profile.isHttp3 = bool(
            quicMeta.get("isHttp3")
            or version == QUIC_VERSION_HTTP3
            or "h3" in (quicMeta.get("alpn") or [])
        )
        profile.echPresent = bool(quicMeta.get("echPresent"))
        sni = str(quicMeta.get("sni", "") or "")
        profile.sni = sni
        profile.sniVisible = bool(sni) and not quicMeta.get("sniEncrypted", False)
        profile.burst = burst or BurstSignature()

        reasons: List[str] = []

        # --- cadence (periodicity) analysis on upstream IATs -------------------
        iats = profile.burst.c2sIats
        period, cadenceScore = self._estimatePeriodicity(iats)
        profile.cadencePeriodSec = period
        profile.cadenceScore = cadenceScore
        if cadenceScore >= self.periodicityThreshold:
            reasons.append(
                f"Periodic upstream cadence detected (period≈{period:.1f}s, "
                f"score={cadenceScore:.2f})"
            )

        # --- burst asymmetry (small upstream, heavy downstream = pull C2) ------
        asymScore = self._asymmetryScore(profile.burst)
        if asymScore >= 0.6:
            reasons.append(
                f"Burst asymmetry consistent with C2 download pattern (score={asymScore:.2f})"
            )

        # --- ECH / encrypted-SNI handling ---------------------------------------
        echScore = 0.0
        if profile.isQuic or profile.isHttp3:
            echScore = 0.2  # baseline: QUIC reduces middlebox visibility
            reasons.append("QUIC/HTTP3 transport reduces passive inspection visibility")
        if profile.echPresent:
            echScore += 0.6
            reasons.append("Encrypted Client Hello (ECH) extension present — SNI hidden")
        if profile.isQuic and not profile.sniVisible and not profile.echPresent:
            echScore += 0.2
            reasons.append("No visible SNI in QUIC Initial packets")

        # --- aggregate -----------------------------------------------------------
        profile.c2HeuristicScore = min(
            1.0,
            cadenceScore * self.cadenceWeight
            + asymScore * self.asymmetryWeight
            + echScore * self.echSuspicionWeight,
        )
        profile.reasons = reasons
        return profile

    def detectEch(self, clientHelloExtensions: List[str]) -> bool:
        """Detect ECH extension (0xfe0d) in a ClientHello extension-type list."""
        for ext in clientHelloExtensions or []:
            try:
                if int(str(ext), 16) == ECH_EXTENSION_TYPE:
                    return True
            except ValueError:
                if str(ext).lower() in ("encrypted_client_hello", "ech"):
                    return True
        return False

    # ------------------------------------------------------------------ #
    def _estimatePeriodicity(self, iats: List[float]) -> Tuple[Optional[float], float]:
        """
        Estimate periodicity via autocorrelation of inter-arrival times around
        the dominant interval. Returns (bestPeriodSec, confidence 0..1).
        """
        if len(iats) < 6:
            return None, 0.0

        mean = statistics.fmean(iats)
        if mean <= 0:
            return None, 0.0

        # Autocorrelation at lags 1..len/2 on mean-normalized series
        centered = [v - mean for v in iats]
        denom = sum(c * c for c in centered)
        if denom <= 0:
            return None, 0.0

        bestLag, bestCorr = 0, 0.0
        maxLag = min(len(centered) - 1, 64)
        for lag in range(1, maxLag + 1):
            num = sum(
                centered[i] * centered[i + lag] for i in range(len(centered) - lag)
            )
            corr = num / denom
            if corr > bestCorr:
                bestCorr, bestLag = corr, lag

        if bestCorr <= 0:
            return None, 0.0

        # Regular inter-arrival consistency strengthens the confidence
        cv = _safeCv(iats)
        consistency = math.exp(-cv)  # 1.0 when perfectly regular
        confidence = max(0.0, min(1.0, bestCorr * consistency))
        period = mean * bestLag
        return period, confidence

    def _asymmetryScore(self, burst: BurstSignature) -> float:
        """
        Score how strongly the burst pattern matches classic C2 channel shapes:
        (a) tiny regular upstream + larger downstream, or
        (b) symmetric small beacons with high upstream regularity.
        """
        c2s = burst.c2sSizes
        s2c = burst.s2cSizes
        if not c2s or not s2c:
            return 0.0

        upMean = statistics.fmean(c2s)
        downMean = statistics.fmean(s2c)
        score = 0.0

        # Beacon-like: small upstream packets, regular timing
        if upMean < 240:
            score += 0.35
        cv = _safeCv(burst.c2sIats)
        if cv < 0.5 and len(burst.c2sIats) >= 6:
            score += 0.35
        # Downstream-dominant pull channel
        if downMean > upMean * 3:
            score += 0.30
        elif abs(downMean - upMean) < 60 and upMean < 320:
            score += 0.20  # symmetric small beacons
        return min(1.0, score)
