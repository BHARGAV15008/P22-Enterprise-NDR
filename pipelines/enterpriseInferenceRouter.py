"""
Enterprise 2-Stage Tiered Inference Router
===========================================
Commercial NDR scaling layer wrapped AROUND the existing
``HybridCnnBiLstmAttention`` inference path (never replacing it):

    Stage 1 — Fast IOC / JA4 / statistical triage (microseconds per flow)
        * known-malicious JA4 fingerprints           -> IOC_BLOCK (skip model)
        * noise-suppressor benign patterns (CDN,     -> BENIGN_FAST (skip model)
          update servers, backup windows, learned)
        * allowlisted IOCs / infrastructure roles    -> BENIGN_FAST
        * QUIC/ECH C2 heuristics above threshold     -> DEEP_SCAN
        * everything else                            -> DEEP_SCAN
    Stage 2 — Deep encrypted-traffic inference (existing model, unchanged)
        * builds the flow sequence the trained checkpoint expects
        * runs the ONNX/TorchScript optimized runtime
          (fallback chain: onnxruntime -> TorchScript -> eager)
        * fuses TLS entropy + temporal invariants for the alert payload
        * emits the normalized alert consumed by the correlation engines

The trained model, its checkpoints and the original InferencePipeline are
reused without modification — the router merely decides WHICH flows deserve
deep-model attention and provides batch/async execution for 10Gbps+ loads.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from encryptedTrafficIDS.models.export.runtimeOptimizer import (
    OptimizedRuntime,
    getOrBuildDefaultRuntime,
)
from encryptedTrafficIDS.features.encryptedAudit.ja4Fingerprinter import JA4Fingerprinter
from encryptedTrafficIDS.features.encryptedAudit.quicEchProfiler import (
    BurstSignature,
    QuicEchProfiler,
)
from encryptedTrafficIDS.features.featureEngineering.tls_entropy_analyzer import (
    TLSEntropyAnalyzer,
    EncryptedPayloadAnalyzer,
)
from encryptedTrafficIDS.features.featureEngineering.temporal_invariant_features import (
    TemporalInvariantExtractor,
)
from encryptedTrafficIDS.correlation.noiseSuppressor import NoiseSuppressor

logger = logging.getLogger(__name__)

DEFAULT_SEQ_LEN = 20
MAX_SEQ_LEN = 512
MAX_PACKETS_PER_FLOW = 2000

CLASS_LABELS = ["Normal", "DoS", "Probe", "U2R", "R2L", "Malware", "Botnet"]
RISK_LEVELS = ("low", "medium", "high", "critical")

TIER_FAST_BENIGN = "fast_benign"
TIER_IOC_BLOCK = "ioc_block"
TIER_DEEP_SCAN = "deep_scan"


@dataclass
class TieredDecision:
    """Outcome of routing one flow through the tiered pipeline."""

    flowId: str
    tier: str                                  # fast_benign / ioc_block / deep_scan
    threatScore: float
    threatClass: str
    confidence: float
    riskLevel: str
    stage1LatencyMs: float
    stage2LatencyMs: float
    totalLatencyMs: float
    reasons: List[str]
    features: Dict[str, float] = field(default_factory=dict)
    explain: Dict[str, Any] = field(default_factory=dict)
    suppressInfo: Dict[str, Any] = field(default_factory=dict)

    def toAlert(self, tenantId: str = "default", siteId: str = "main",
                sensorId: str = "", flowMeta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Normalized alert consumed by EntityRiskEngine / SOAR / SIEM."""
        meta = flowMeta or {}
        return {
            "flowId": self.flowId,
            "tenantId": tenantId,
            "siteId": siteId,
            "sensorId": sensorId,
            "timestamp": time.time(),
            "srcIp": meta.get("srcIp", meta.get("src_ip", "")),
            "dstIp": meta.get("dstIp", meta.get("dst_ip", "")),
            "srcPort": meta.get("srcPort", meta.get("src_port", 0)),
            "dstPort": meta.get("dstPort", meta.get("dst_port", 0)),
            "protocol": meta.get("protocol", "tcp"),
            "srcInternal": meta.get("srcInternal", meta.get("src_internal", True)),
            "dstInternal": meta.get("dstInternal", meta.get("dst_internal", False)),
            "threatScore": round(self.threatScore, 4),
            "threatClass": self.threatClass,
            "confidence": round(self.confidence, 4),
            "riskLevel": self.riskLevel,
            "bytesC2S": meta.get("bytesC2S", meta.get("bytes_c2s", 0)),
            "bytesS2C": meta.get("bytesS2C", meta.get("bytes_s2c", 0)),
            "pktsC2S": meta.get("pktsC2S", meta.get("pkts_c2s", 0)),
            "pktsS2C": meta.get("pktsS2C", meta.get("pkts_s2c", 0)),
            "durationSec": meta.get("durationSec", meta.get("duration_sec", 0)),
            "sni": meta.get("sni", ""),
            "ja4": meta.get("ja4", ""),
            "ja4Verdict": meta.get("ja4Verdict", ""),
            "ja4Reason": meta.get("ja4Reason", ""),
            "tlsVersion": meta.get("tlsVersion", ""),
            "cipherSuite": meta.get("cipherSuite", ""),
            "tlsEntropy": meta.get("tlsEntropy", self.features.get("tlsEntropy", 0.0)),
            "ech": bool(meta.get("ech", False)),
            "isQuic": bool(meta.get("isQuic", False)),
            "userId": meta.get("userId", ""),
            "routerTier": self.tier,
            "routerReasons": self.reasons,
            "shadowAi": meta.get("shadowAi", {}),
        }


class FlowSequenceEncoder:
    """
    Encodes a packet stream into the (seqLen, inputDim=1) float32 sequence the
    trained HybridCnnBiLstmAttention checkpoint consumes: direction-signed,
    length-normalized packet sizes, resampled to a fixed window.
    """

    def __init__(self, seqLen: int = DEFAULT_SEQ_LEN, maxPacketBytes: float = 1500.0) -> None:
        self.seqLen = seqLen
        self.maxPacketBytes = maxPacketBytes

    def encode(self, packets: List[Dict[str, Any]]) -> np.ndarray:
        sequence = np.zeros(self.seqLen, dtype=np.float32)
        if not packets:
            return sequence

        signed = []
        for pkt in packets[:MAX_PACKETS_PER_FLOW]:
            size = float(pkt.get("size", 0) or 0)
            direction = str(pkt.get("direction", "client_to_server"))
            sign = -1.0 if direction in ("server_to_client", "s2c", "downstream") else 1.0
            signed.append(sign * min(size, self.maxPacketBytes) / self.maxPacketBytes)

        if len(signed) >= self.seqLen:
            idx = np.linspace(0, len(signed) - 1, self.seqLen).astype(int)
            sequence = np.asarray([signed[i] for i in idx], dtype=np.float32)
        else:
            sequence[: len(signed)] = np.asarray(signed, dtype=np.float32)
        return sequence

    def encodeBatch(self, flows: List[Dict[str, Any]]) -> np.ndarray:
        """Encode N flows -> (N, seqLen, inputDim=1) float32 array."""
        return np.stack([self.encode(f.get("packets", [])) for f in flows])[..., None]


class EnterpriseInferenceRouter:
    """
    Two-stage tiered inference router.

    Usage:
        >>> router = EnterpriseInferenceRouter()
        >>> decision = router.classifyFlow(flowDict)
        >>> alert = decision.toAlert(tenantId, siteId, sensorId, flowMeta)
        >>> decisions = router.classifyBatch(flows)     # 10Gbps+ batch path
    """

    def __init__(
        self,
        runtime: Optional[OptimizedRuntime] = None,
        noiseSuppressor: Optional[NoiseSuppressor] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        cfg = config or {}
        self.runtime = runtime or getOrBuildDefaultRuntime()
        self.noiseSuppressor = noiseSuppressor or NoiseSuppressor()
        self.ja4 = JA4Fingerprinter()
        self.quicProfiler = QuicEchProfiler()
        self.tlsAnalyzer = TLSEntropyAnalyzer()
        self.payloadAnalyzer = EncryptedPayloadAnalyzer()
        self.temporalExtractor = TemporalInvariantExtractor(
            min_packets=int(cfg.get("temporalMinPackets", 10))
        )
        self.encoder = FlowSequenceEncoder(seqLen=int(cfg.get("seqLen", DEFAULT_SEQ_LEN)))

        self.deepScanThreshold = float(cfg.get("deepScanThreshold", 0.35))
        self.highRiskThreshold = float(cfg.get("highRiskThreshold", 0.60))
        self.criticalRiskThreshold = float(cfg.get("criticalRiskThreshold", 0.80))
        self.echDeepScanScore = float(cfg.get("echDeepScanScore", 0.55))
        self._lock = threading.Lock()

        self.stats = {
            "flowsSeen": 0,
            "fastBenign": 0,
            "iocBlock": 0,
            "deepScan": 0,
            "stage1TimeMs": 0.0,
            "stage2TimeMs": 0.0,
        }

    # ------------------------------------------------------------------ #
    # Stage 1: fast triage
    # ------------------------------------------------------------------ #
    def _stage1Triage(self, flow: Dict[str, Any]) -> Tuple[str, List[str], Dict[str, Any]]:
        reasons: List[str] = []
        suppressInfo: Dict[str, Any] = {}

        # 1. IOC allowlist (SOC-maintained)
        sni = str(flow.get("sni") or "")
        dstIp = str(flow.get("dstIp") or flow.get("dst_ip") or "")
        if sni and self.noiseSuppressor.isAllowlistedIoc(sni):
            return TIER_FAST_BENIGN, ["IOC allowlisted by analyst"], suppressInfo
        if dstIp and self.noiseSuppressor.isAllowlistedIoc(dstIp):
            return TIER_FAST_BENIGN, ["IOC allowlisted by analyst"], suppressInfo

        # 2. Known-malicious JA4 -> immediate block tier
        tlsMeta = flow.get("tls") or flow.get("tlsMeta") or {}
        ja4Fp = str(flow.get("ja4") or tlsMeta.get("ja4") or "")
        if not ja4Fp and tlsMeta:
            result = self.ja4.fingerprintSession(tlsMeta)
            ja4Fp = result.ja4
            flow.setdefault("ja4", result.ja4)
            flow.setdefault("ja4Verdict", result.verdict)
            flow.setdefault("ja4Reason", result.verdictReason)
        if ja4Fp and str(flow.get("ja4Verdict", "")) == "malicious":
            return TIER_IOC_BLOCK, [str(flow.get("ja4Reason", "malicious JA4"))], suppressInfo

        # 3. Noise suppressor benign patterns
        verdict = self.noiseSuppressor.evaluate(flow)
        suppressInfo = verdict
        if verdict.get("verdict") == "suppress":
            return TIER_FAST_BENIGN, [f"benign pattern: {verdict.get('reason')}"], suppressInfo

        # 4. QUIC/ECH C2 heuristics above threshold -> escalate
        quicMeta = flow.get("quic") or {}
        if quicMeta:
            burst = BurstSignature(
                c2sSizes=[p.get("size", 0) for p in flow.get("packets", [])
                          if str(p.get("direction", "")) in ("client_to_server", "c2s")],
                s2cSizes=[p.get("size", 0) for p in flow.get("packets", [])
                          if str(p.get("direction", "")) in ("server_to_client", "s2c")],
                c2sIats=flow.get("c2sIats", []),
                s2cIats=flow.get("s2cIats", []),
            )
            profile = self.quicProfiler.profileFlow(quicMeta, burst)
            flow["quicProfile"] = profile.toDict()
            if profile.c2HeuristicScore >= self.echDeepScanScore:
                reasons.append(f"QUIC/ECH C2 heuristic score {profile.c2HeuristicScore:.2f}")

        # 5. default: deep scan
        if not reasons:
            reasons.append("no fast-path verdict matched; escalated to deep scan")
        return TIER_DEEP_SCAN, reasons, suppressInfo

    # ------------------------------------------------------------------ #
    # Stage 2: deep model inference
    # ------------------------------------------------------------------ #
    def _stage2DeepScan(self, flow: Dict[str, Any]) -> Tuple[float, str, float, Dict[str, float], Dict[str, Any]]:
        start = time.perf_counter()
        sequence = self.encoder.encode(flow.get("packets", []))
        # (seq,) -> (batch=1, seq, inputDim=1) — the checkpoint's expected layout
        x = torch.from_numpy(sequence).unsqueeze(0).unsqueeze(-1)

        prediction = self.runtime.predictSingleDict(x)

        # threat score = 1 - P(Normal) using the trained 7-class head
        probs = prediction["probabilities"]
        normalProb = probs[0] if len(probs) > 0 else 1.0
        threatScore = float(min(1.0, max(0.0, 1.0 - normalProb)))

        # Feature enrichment: TLS entropy + temporal invariants (existing modules)
        features = self._extractEnrichment(flow)
        features["modelThreatProbability"] = threatScore
        features["modelConfidence"] = float(prediction["confidence"])

        explain = {
            "classLabel": prediction.get("classLabel", ""),
            "probabilities": probs,
            "attention": self._attentionTopK(flow, x),
        }

        latencyMs = (time.perf_counter() - start) * 1000.0
        return threatScore, prediction.get("classLabel", "Unknown"), float(prediction["confidence"]), features, explain

    def _extractEnrichment(self, flow: Dict[str, Any]) -> Dict[str, float]:
        features: Dict[str, float] = {}
        packets = flow.get("packets", [])
        if packets:
            try:
                invariantsDF = self.temporalExtractor.extract_flow_invariants([flow])
                if not invariantsDF.empty:
                    row = invariantsDF.iloc[0].to_dict()
                    for key in ("ia_cv", "burst_ratio", "idle_ratio", "size_entropy",
                                "size_autocorr", "period_strength", "hurst_exp",
                                "fractal_dim", "bidir_ratio"):
                        val = row.get(key)
                        if isinstance(val, (int, float)) and math.isfinite(float(val)):
                            features[key] = float(val)
            except Exception as exc:
                logger.debug("temporal invariants unavailable: %s", exc)

        tlsMeta = flow.get("tls") or flow.get("tlsMeta") or {}
        if tlsMeta:
            try:
                tlsDF = self.tlsAnalyzer.extract_handshake_features([dict(tlsMeta)])
                if not tlsDF.empty:
                    row = tlsDF.iloc[0].to_dict()
                    for key in ("cipher_suite_entropy", "certificate_entropy",
                                "extension_entropy", "handshake_duration",
                                "total_handshake_bytes"):
                        val = row.get(key)
                        if isinstance(val, (int, float)):
                            features[f"tls_{key}"] = float(val)
            except Exception as exc:
                logger.debug("tls entropy enrichment unavailable: %s", exc)

        features["tlsEntropy"] = float(flow.get("tlsEntropy", 0.0) or 0.0)
        sizesC2S = [p.get("size", 0) for p in packets
                    if str(p.get("direction")) in ("client_to_server", "c2s")]
        sizesS2C = [p.get("size", 0) for p in packets
                    if str(p.get("direction")) in ("server_to_client", "s2c")]
        if sizesC2S and sizesS2C:
            features["byteAsymmetryRatio"] = float(sum(sizesC2S) / max(sum(sizesS2C), 1))
        return features

    def _attentionTopK(self, flow: Dict[str, Any], x, k: int = 5) -> List[Dict[str, Any]]:
        try:
            weights = self.runtime.attentionWeights(x)[0]  # x: (1, seq, 1)
            seq = self.encoder.encode(flow.get("packets", []))
            topIdx = np.argsort(-weights)[:k]
            return [
                {"position": int(i),
                 "weight": round(float(weights[i]), 4),
                 "encodedSize": round(float(seq[i]), 3)}
                for i in topIdx
            ]
        except Exception as exc:
            logger.debug("attention extraction unavailable: %s", exc)
            return []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def classifyFlow(self, flow: Dict[str, Any]) -> TieredDecision:
        """Route one flow through the tiered pipeline."""
        t0 = time.perf_counter()
        flowId = str(flow.get("flowId", flow.get("flow_id", f"flow-{int(t0*1e6)}")))
        self.stats["flowsSeen"] += 1

        tier, reasons, suppressInfo = self._stage1Triage(flow)
        stage1Ms = (time.perf_counter() - t0) * 1000.0
        self.stats["stage1TimeMs"] += stage1Ms

        threatScore, threatClass, confidence = 0.0, "Normal", 1.0
        features: Dict[str, float] = {}
        explain: Dict[str, Any] = {}
        stage2Ms = 0.0

        if tier == TIER_FAST_BENIGN:
            self.stats["fastBenign"] += 1
        elif tier == TIER_IOC_BLOCK:
            self.stats["iocBlock"] += 1
            threatScore = 0.99
            threatClass = "Malware"
            confidence = 0.99
        else:
            self.stats["deepScan"] += 1
            t2 = time.perf_counter()
            threatScore, threatClass, confidence, features, explain = self._stage2DeepScan(flow)
            stage2Ms = (time.perf_counter() - t2) * 1000.0
            self.stats["stage2TimeMs"] += stage2Ms
            # analyst feedback raises the per-asset deep-scan bar
            assetBar = self.noiseSuppressor.assetThreshold(flow.get("srcIp", ""), self.deepScanThreshold)
            if threatScore < assetBar:
                tier = TIER_FAST_BENIGN
                reasons.append(f"score {threatScore:.3f} below analyst-tuned asset threshold {assetBar:.2f}")
                self.stats["fastBenign"] += 1
                self.stats["deepScan"] -= 1
                threatScore = min(threatScore, 0.25)
                threatClass = "Normal"

        totalMs = (time.perf_counter() - t0) * 1000.0
        riskLevel = self._riskLevel(threatScore, tier)
        return TieredDecision(
            flowId=flowId, tier=tier, threatScore=threatScore,
            threatClass=threatClass, confidence=confidence, riskLevel=riskLevel,
            stage1LatencyMs=stage1Ms, stage2LatencyMs=stage2Ms, totalLatencyMs=totalMs,
            reasons=reasons, features=features, explain=explain, suppressInfo=suppressInfo,
        )

    def classifyBatch(self, flows: List[Dict[str, Any]]) -> List[TieredDecision]:
        """
        Batch routing: stage 1 per flow, then a single vectorized stage-2 pass
        over all escalated flows (efficient for 10Gbps+ ingestion windows).
        """
        decisions: List[Optional[TieredDecision]] = [None] * len(flows)
        deepIndices: List[int] = []
        t0 = time.perf_counter()

        for i, flow in enumerate(flows):
            tier, reasons, suppressInfo = self._stage1Triage(flow)
            self.stats["flowsSeen"] += 1
            if tier == TIER_IOC_BLOCK:
                self.stats["iocBlock"] += 1
                decisions[i] = TieredDecision(
                    flowId=str(flow.get("flowId", flow.get("flow_id", f"flow-{i}"))),
                    tier=tier, threatScore=0.99, threatClass="Malware", confidence=0.99,
                    riskLevel="critical", stage1LatencyMs=0.0, stage2LatencyMs=0.0,
                    totalLatencyMs=0.0, reasons=reasons, suppressInfo=suppressInfo,
                )
            elif tier == TIER_FAST_BENIGN:
                self.stats["fastBenign"] += 1
                decisions[i] = TieredDecision(
                    flowId=str(flow.get("flowId", flow.get("flow_id", f"flow-{i}"))),
                    tier=tier, threatScore=0.0, threatClass="Normal", confidence=1.0,
                    riskLevel="low", stage1LatencyMs=0.0, stage2LatencyMs=0.0,
                    totalLatencyMs=0.0, reasons=reasons, suppressInfo=suppressInfo,
                )
            else:
                self.stats["deepScan"] += 1
                deepIndices.append(i)

        if deepIndices:
            t2 = time.perf_counter()
            sequences = self.encoder.encodeBatch([flows[i] for i in deepIndices])
            probs = self.runtime.predictProba(sequences)
            stage2Ms = (time.perf_counter() - t2) * 1000.0
            self.stats["stage2TimeMs"] += stage2Ms

            for row, i in enumerate(deepIndices):
                flow = flows[i]
                threatScore = float(min(1.0, max(0.0, 1.0 - probs[row][0])))
                classIdx = int(np.argmax(probs[row]))
                classLabel = self.runtime.classLabels[: probs.shape[1]][classIdx]
                assetBar = self.noiseSuppressor.assetThreshold(flow.get("srcIp", ""), self.deepScanThreshold)
                reasons = ["no fast-path verdict matched; escalated to deep scan"]
                tier = TIER_DEEP_SCAN
                if threatScore < assetBar:
                    tier = TIER_FAST_BENIGN
                    threatScore = min(threatScore, 0.25)
                    classLabel = "Normal"
                    reasons.append(f"score below analyst-tuned asset threshold {assetBar:.2f}")
                features = self._extractEnrichment(flow)
                features["modelThreatProbability"] = threatScore
                decisions[i] = TieredDecision(
                    flowId=str(flow.get("flowId", flow.get("flow_id", f"flow-{i}"))),
                    tier=tier, threatScore=threatScore, threatClass=classLabel,
                    confidence=float(probs[row][classIdx]), riskLevel=self._riskLevel(threatScore, tier),
                    stage1LatencyMs=0.0, stage2LatencyMs=stage2Ms / len(deepIndices),
                    totalLatencyMs=stage2Ms / len(deepIndices),
                    reasons=reasons, features=features,
                )

        self.stats["stage1TimeMs"] += (time.perf_counter() - t0) * 1000.0
        return [d for d in decisions if d is not None]

    def routerStats(self) -> Dict[str, Any]:
        total = max(self.stats["flowsSeen"], 1)
        return {
            **self.stats,
            "fastBenignRate": round(self.stats["fastBenign"] / total, 3),
            "iocBlockRate": round(self.stats["iocBlock"] / total, 3),
            "deepScanRate": round(self.stats["deepScan"] / total, 3),
            "avgStage1Ms": round(self.stats["stage1TimeMs"] / total, 3),
            "avgStage2Ms": round(self.stats["stage2TimeMs"] / max(self.stats["deepScan"], 1), 3),
            "runtime": self.runtime.stats() if self.runtime else {},
        }

    def _riskLevel(self, threatScore: float, tier: str) -> str:
        if tier == TIER_IOC_BLOCK or threatScore >= self.criticalRiskThreshold:
            return "critical"
        if threatScore >= self.highRiskThreshold:
            return "high"
        if threatScore >= self.deepScanThreshold:
            return "medium"
        return "low"


import torch  # noqa: E402  (kept at bottom to keep the module import light)
