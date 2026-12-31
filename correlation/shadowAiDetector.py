"""
Shadow AI & Unauthorized LLM Exfiltration Detector
===================================================
Detects unauthorized enterprise usage of external LLM / GenAI APIs and covert
HTTPS data exfiltration to them, using ONLY encrypted-traffic signals:

1. **Destination fingerprinting** — known GenAI provider SNIs / IP prefixes /
   TLS fingerprints (JA4) observed without an approved-use tag.
2. **Token-streaming cadence** — GenAI chat traffic has a characteristic shape:
   a *steady, small* outbound upload (the prompt, often once per session) followed
   by *bursty, chunked* downstream traffic (Server-Sent Events token streaming)
   with highly regular chunk pacing.
3. **Volume asymmetry escalation** — unusually large outbound payloads to a
   GenAI endpoint indicates document/code exfiltration, not chat.

Combines these with the platform's existing ``tls_entropy`` and outbound
byte-asymmetry features. Verdicts feed the entity risk engine
(``shadow_ai_usage`` signal -> MITRE T1048.02).
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Known GenAI / LLM provider endpoints (SNI suffixes & platform markers).
# Operations teams maintain the approved list per tenant; anything unapproved
# that matches this table is "shadow AI".
# ---------------------------------------------------------------------------
KNOWN_GENAI_SNI = {
    "openai.com": "OpenAI",
    "api.openai.com": "OpenAI API",
    "chatgpt.com": "ChatGPT",
    "anthropic.com": "Anthropic",
    "claude.ai": "Claude",
    "gemini.google.com": "Google Gemini",
    "generativelanguage.googleapis.com": "Gemini API",
    "copilot.microsoft.com": "Microsoft Copilot",
    "grok.com": "Grok",
    "x.ai": "xAI",
    "deepseek.com": "DeepSeek",
    "api.deepseek.com": "DeepSeek API",
    "mistral.ai": "Mistral",
    "huggingface.co": "Hugging Face",
    "perplexity.ai": "Perplexity",
    "poe.com": "Poe",
    "character.ai": "Character.AI",
    "notion.so": "Notion AI",
    "codeium.com": "Codeium",
    "cursor.sh": "Cursor",
    "githubcopilot.com": "GitHub Copilot",
}

# Streaming SSE chunk pacing signature (seconds between downstream chunks)
SSE_CHUNK_IAT_MIN = 0.02
SSE_CHUNK_IAT_MAX = 0.6

TOKEN_STREAM_PROMPT_RATIO = 0.18        # upstream bytes / downstream bytes for a chat turn
EXFIL_PROMPT_RATIO = 1.2                # upstream >= downstream => document upload
EXFIL_MIN_UPSTREAM_BYTES = 512 * 1024   # 512KB outbound to a GenAI endpoint


@dataclass
class ShadowAiFinding:
    detected: bool
    provider: str = ""
    riskScore: float = 0.0            # 0..1
    usageKind: str = ""               # chat / api_usage / exfiltration / streaming
    evidence: List[str] = field(default_factory=list)
    sni: str = ""
    approved: bool = False

    def toDict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "provider": self.provider,
            "riskScore": round(self.riskScore, 3),
            "usageKind": self.usageKind,
            "evidence": self.evidence,
            "sni": self.sni,
            "approved": self.approved,
        }


class ShadowAiDetector:
    """
    Usage:
        >>> detector = ShadowAiDetector(approvedProviders=["openai.com"])
        >>> finding = detector.analyze(flow)   # flow dict with sni/bytes/IAT stats
        >>> if finding.detected and not finding.approved: flagShadowAi(flow, finding)
    """

    def __init__(
        self,
        approvedProviders: Optional[List[str]] = None,
        exfilMinUpstreamBytes: int = EXFIL_MIN_UPSTREAM_BYTES,
    ) -> None:
        self.approvedProviders = {p.lower() for p in (approvedProviders or [])}
        self.exfilMinUpstreamBytes = exfilMinUpstreamBytes

    # ------------------------------------------------------------------ #
    def analyze(self, flow: Dict[str, Any]) -> ShadowAiFinding:
        sni = str(flow.get("sni") or flow.get("tlsSni") or "").lower()
        provider = self._matchProvider(sni)

        if provider is None:
            return ShadowAiFinding(detected=False)

        approved = self._isApproved(sni)
        bytesC2S = int(flow.get("bytesC2S", flow.get("bytes_c2s", 0)) or 0)
        bytesS2C = int(flow.get("bytesS2C", flow.get("bytes_s2c", 0)) or 0)
        pktsS2C = int(flow.get("pktsS2C", flow.get("pkts_s2c", 0)) or 0)
        durationSec = float(flow.get("durationSec", flow.get("duration_sec", 0)) or 0) or 1e-6

        evidence: List[str] = []
        riskScore = 0.45
        usageKind = "api_usage"

        evidence.append(f"GenAI endpoint contacted: {provider} ({sni})")
        if not approved:
            riskScore += 0.2
            evidence.append("Provider not on tenant approved list")

        # Token-streaming cadence detection
        s2cIats = flow.get("s2cIats") or []
        streamingScore = self._streamingCadenceScore(s2cIats, pktsS2C, durationSec)
        if streamingScore >= 0.6:
            usageKind = "streaming"
            riskScore += 0.15 * streamingScore
            evidence.append(
                f"SSE token-streaming cadence detected (score {streamingScore:.2f}, "
                f"{pktsS2C} downstream chunks in {durationSec:.1f}s)"
            )

        # Volume asymmetry analysis
        upstreamRatio = bytesC2S / max(bytesS2C, 1)
        if bytesC2S >= self.exfilMinUpstreamBytes and upstreamRatio >= EXFIL_PROMPT_RATIO:
            usageKind = "exfiltration"
            riskScore = min(1.0, riskScore + 0.35)
            evidence.append(
                f"Large outbound payload {bytesC2S / 1024:.0f}KB vs inbound "
                f"{bytesS2C / 1024:.0f}KB (ratio {upstreamRatio:.2f}) — consistent with "
                "document/code upload rather than prompt traffic"
            )
        elif upstreamRatio <= TOKEN_STREAM_PROMPT_RATIO and pktsS2C > 8:
            usageKind = "chat"
            evidence.append(
                f"Prompt/response shape typical of chat session (up/down ratio {upstreamRatio:.3f})"
            )

        # TLS entropy corroboration
        tlsEntropy = float(flow.get("tlsEntropy", 0.0) or 0.0)
        if tlsEntropy >= 7.2:
            riskScore += 0.05
            evidence.append(f"High TLS payload entropy ({tlsEntropy:.2f})")

        detected = riskScore >= 0.5
        return ShadowAiFinding(
            detected=detected,
            provider=provider,
            riskScore=min(1.0, riskScore),
            usageKind=usageKind,
            evidence=evidence,
            sni=sni,
            approved=approved,
        )

    # ------------------------------------------------------------------ #
    def analyzeSession(self, flows: List[Dict[str, Any]]) -> ShadowAiFinding:
        """Aggregate finding across a multi-flow session (retry/resume aware)."""
        providerFlows = [f for f in flows if self._matchProvider(str(f.get("sni", "")))]
        if not providerFlows:
            return ShadowAiFinding(detected=False)
        merged: Dict[str, Any] = {
            "sni": providerFlows[0].get("sni", ""),
            "bytesC2S": sum(int(f.get("bytesC2S", f.get("bytes_c2s", 0)) or 0) for f in providerFlows),
            "bytesS2C": sum(int(f.get("bytesS2C", f.get("bytes_s2c", 0)) or 0) for f in providerFlows),
            "pktsS2C": sum(int(f.get("pktsS2C", f.get("pkts_s2c", 0)) or 0) for f in providerFlows),
            "durationSec": sum(float(f.get("durationSec", f.get("duration_sec", 0)) or 0) for f in providerFlows),
            "s2cIats": [iat for f in providerFlows for iat in (f.get("s2cIats") or [])],
            "tlsEntropy": max(float(f.get("tlsEntropy", 0.0) or 0.0) for f in providerFlows),
        }
        return self.analyze(merged)

    # ------------------------------------------------------------------ #
    def _matchProvider(self, sni: str) -> Optional[str]:
        if not sni:
            return None
        lowered = sni.lower()
        if lowered in KNOWN_GENAI_SNI:
            return KNOWN_GENAI_SNI[lowered]
        for candidate, provider in KNOWN_GENAI_SNI.items():
            if lowered.endswith("." + candidate) or lowered.endswith(candidate):
                return provider
        return None

    def _isApproved(self, sni: str) -> bool:
        if not self.approvedProviders:
            return False
        lowered = sni.lower()
        return any(lowered == a or lowered.endswith("." + a) for a in self.approvedProviders)

    @staticmethod
    def _streamingCadenceScore(s2cIats: List[float], pktsS2C: int, durationSec: float) -> float:
        """
        Score how strongly downstream packet timing matches SSE token streaming:
        many chunks at highly regular sub-second intervals over a longer session.
        """
        if len(s2cIats) < 8 or pktsS2C < 8:
            return 0.0
        inRange = [i for i in s2cIats if SSE_CHUNK_IAT_MIN <= i <= SSE_CHUNK_IAT_MAX]
        fractionInRange = len(inRange) / len(s2cIats)
        mean = statistics.fmean(s2cIats)
        cv = (statistics.pstdev(s2cIats) / mean) if mean > 0 else 1.0
        regularity = max(0.0, 1.0 - min(cv, 1.5))
        sessionLong = min(1.0, durationSec / 10.0)
        return max(0.0, min(1.0, fractionInRange * 0.6 + regularity * 0.25 + sessionLong * 0.15))
