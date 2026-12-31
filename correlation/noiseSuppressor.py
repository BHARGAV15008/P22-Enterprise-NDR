"""
Noise & False-Positive Suppressor
==================================
Keeps SOC signal-to-noise high without retraining the core neural network:

1. **Static benign patterns** — CDN edge nodes, OS update servers, approved
   backup windows, internal infrastructure roles (DNS/DC/NAT) get a
   fast-path *BENIGN* verdict before deep inference is spent.
2. **Learned suppression** — recurring benign (src,dst,service) tuples are
   remembered with decay; repeated analysts-verdicted-benign pairs raise the
   per-asset anomaly threshold dynamically.
3. **Analyst feedback loop** — ``submitFeedback(mark_benign / confirm_threat)``
   adjusts per-asset thresholds and IOC allowlists in real time. The neural
   model stays untouched; the router merely routes less/more aggressively.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DECAY_HALF_LIFE_SECONDS = 7 * 24 * 3600


@dataclass
class SuppressionRule:
    ruleId: str
    kind: str                       # cdn / update_server / backup_window / allowlist / analyst
    pattern: Dict[str, Any]         # e.g. {"sniSuffix": "cloudfront.net"} or {"dstIp": "10.0.0.5"}
    reason: str
    createdAt: float = field(default_factory=time.time)
    enabled: bool = True
    hitCount: int = 0


@dataclass
class FeedbackRecord:
    feedbackId: str
    alertId: str
    flowId: str
    srcIp: str
    dstIp: str
    verdict: str                    # benign / threat
    analyst: str
    note: str
    timestamp: float
    previousScore: float = 0.0


class NoiseSuppressor:
    """
    Deterministic + learned false-positive suppression engine.

    Usage:
        >>> suppressor = NoiseSuppressor()
        >>> verdict = suppressor.evaluate(flow)          # "suppress" | "pass"
        >>> suppressor.submitFeedback(alertId, flow, "benign", analyst="jane")
    """

    def __init__(
        self,
        redisClient: Any = None,
        tenantId: str = "default",
        learnedSuppressionThreshold: int = 3,
        thresholdBoost: float = 0.08,
        maxThreshold: float = 0.95,
    ) -> None:
        self._redis = redisClient
        self.tenantId = tenantId
        self._lock = threading.RLock()
        self._prefix = f"ndr:{{{tenantId}}}:noise"
        self._rules: Dict[str, SuppressionRule] = {}
        self._learnedPairs: Dict[Tuple[str, str, str], Dict[str, float]] = {}
        self._assetThresholds: Dict[str, float] = {}
        self._allowlistedIocs: Dict[str, str] = {}
        self._feedbackHistory: List[FeedbackRecord] = []
        self._learnedThreshold = learnedSuppressionThreshold
        self._thresholdBoost = thresholdBoost
        self._maxThreshold = maxThreshold
        self._installDefaultRules()

    # ------------------------------------------------------------------ #
    # Default benign infrastructure rules
    # ------------------------------------------------------------------ #
    def _installDefaultRules(self) -> None:
        defaults = [
            SuppressionRule("cdn-edge", "cdn", {"sniSuffix": "cloudfront.net"},
                            "CDN edge node traffic"),
            SuppressionRule("cdn-akamai", "cdn", {"sniSuffix": "akamaiedge.net"},
                            "CDN edge node traffic"),
            SuppressionRule("cdn-azure", "cdn", {"sniSuffix": "azureedge.net"},
                            "CDN edge node traffic"),
            SuppressionRule("cdn-cloudflare", "cdn", {"sniSuffix": "cloudflare.com"},
                            "CDN edge node traffic"),
            SuppressionRule("update-windows", "update_server", {"dstIpSuffix": ".windowsupdate.com"},
                            "Windows OS update service"),
            SuppressionRule("update-ubuntu", "update_server", {"dstIpSuffix": ".ubuntu.com"},
                            "Ubuntu OS update service"),
            SuppressionRule("update-apple", "update_server", {"dstIpSuffix": ".apple.com"},
                            "Apple OS update service"),
        ]
        for rule in defaults:
            self._rules[rule.ruleId] = rule

    def addRule(self, ruleId: str, kind: str, pattern: Dict[str, Any], reason: str) -> SuppressionRule:
        rule = SuppressionRule(ruleId=ruleId, kind=kind, pattern=pattern, reason=reason)
        with self._lock:
            self._rules[ruleId] = rule
        return rule

    def removeRule(self, ruleId: str) -> bool:
        with self._lock:
            return self._rules.pop(ruleId, None) is not None

    def addBackupWindow(self, srcIp: str, dstIp: str, startHourUtc: int, endHourUtc: int) -> SuppressionRule:
        """Approved backup traffic inside the scheduled window is suppressed."""
        rule = SuppressionRule(
            ruleId=f"backup-{srcIp}-{dstIp}-{startHourUtc}-{endHourUtc}",
            kind="backup_window",
            pattern={"srcIp": srcIp, "dstIp": dstIp,
                     "startHourUtc": startHourUtc, "endHourUtc": endHourUtc},
            reason="Approved backup schedule",
        )
        with self._lock:
            self._rules[rule.ruleId] = rule
        return rule

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns {"verdict": "suppress"|"pass", "reason": str, "ruleId": str}.

        Suppressed flows skip deep model inference (Stage-1 triage benefit).
        """
        sni = str(flow.get("sni") or flow.get("tlsSni") or "").lower()
        dstIp = str(flow.get("dstIp") or flow.get("dst_ip") or "")
        srcIp = str(flow.get("srcIp") or flow.get("src_ip") or "")
        now = time.gmtime(time.time())
        hourUtc = now.tm_hour

        with self._lock:
            rules = list(self._rules.values())

        for rule in rules:
            if not rule.enabled:
                continue
            pattern = rule.pattern
            matched = False
            if "sniSuffix" in pattern and sni.endswith(pattern["sniSuffix"]):
                matched = True
            if "dstIpSuffix" in pattern and sni.endswith(pattern["dstIpSuffix"]):
                matched = True
            if "dstIp" in pattern and dstIp == pattern["dstIp"]:
                matched = True
            if "srcIp" in pattern and srcIp == pattern["srcIp"] and "dstIp" in pattern:
                matched = matched and dstIp == pattern["dstIp"]
                start, end = pattern.get("startHourUtc", 0), pattern.get("endHourUtc", 24)
                if not (start <= hourUtc < end or (start > end and (hourUtc >= start or hourUtc < end))):
                    matched = False
            if matched:
                rule.hitCount += 1
                return {"verdict": "suppress", "reason": rule.reason,
                        "ruleId": rule.ruleId, "kind": rule.kind}

        # Learned pair suppression
        key = (srcIp, dstIp, str(flow.get("dstPort", flow.get("dst_port", ""))))
        with self._lock:
            entry = self._learnedPairs.get(key)
        if entry and entry["benignCount"] >= self._learnedThreshold:
            # decay check
            if self._decayFactor(entry["lastSeen"]) > 0.25:
                return {
                    "verdict": "suppress",
                    "reason": (f"Analyst-confirmed benign pattern seen "
                               f"{int(entry['benignCount'])}x for {srcIp}->{dstIp}:{key[2]}"),
                    "ruleId": f"learned:{srcIp}>{dstIp}:{key[2]}",
                    "kind": "learned",
                }
            with self._lock:
                self._learnedPairs.pop(key, None)

        return {"verdict": "pass", "reason": "", "ruleId": "", "kind": ""}

    def assetThreshold(self, assetIp: str, baseThreshold: float) -> float:
        """Per-asset dynamic threshold (raised by analyst benign verdicts)."""
        with self._lock:
            boost = self._assetThresholds.get(assetIp, 0.0)
        return min(self._maxThreshold, baseThreshold + boost)

    def isAllowlistedIoc(self, ioc: str) -> bool:
        with self._lock:
            return ioc in self._allowlistedIocs

    def allowlistIoc(self, ioc: str, reason: str, analyst: str = "system") -> None:
        with self._lock:
            self._allowlistedIocs[ioc] = f"{reason} (by {analyst})"

    # ------------------------------------------------------------------ #
    # Analyst feedback loop
    # ------------------------------------------------------------------ #
    def submitFeedback(
        self,
        alertId: str,
        flow: Dict[str, Any],
        verdict: str,
        analyst: str = "unknown",
        note: str = "",
        previousScore: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Record analyst verdict and adapt detection thresholds.

        verdict: "benign" or "threat"
        Returns the applied adaptation summary.
        """
        verdict = verdict.lower().strip()
        if verdict not in ("benign", "threat"):
            raise ValueError("verdict must be 'benign' or 'threat'")

        srcIp = str(flow.get("srcIp") or flow.get("src_ip") or "0.0.0.0")
        dstIp = str(flow.get("dstIp") or flow.get("dst_ip") or "0.0.0.0")
        dstPort = str(flow.get("dstPort", flow.get("dst_port", "")))

        record = FeedbackRecord(
            feedbackId=f"fb-{int(time.time()*1000)}-{alertId}",
            alertId=alertId,
            flowId=str(flow.get("flowId", flow.get("flow_id", ""))),
            srcIp=srcIp, dstIp=dstIp, verdict=verdict, analyst=analyst,
            note=note, timestamp=time.time(), previousScore=previousScore,
        )

        applied: List[str] = []
        with self._lock:
            self._feedbackHistory.append(record)
            if len(self._feedbackHistory) > 5000:
                self._feedbackHistory = self._feedbackHistory[-5000:]

            key = (srcIp, dstIp, dstPort)
            entry = self._learnedPairs.setdefault(key, {"benignCount": 0.0, "threatCount": 0.0,
                                                        "lastSeen": time.time()})
            entry["lastSeen"] = time.time()
            if verdict == "benign":
                entry["benignCount"] += 1
                boost = self._thresholdBoost * min(5, entry["benignCount"])
                current = self._assetThresholds.get(srcIp, 0.0)
                self._assetThresholds[srcIp] = min(self._maxThreshold - 0.05, current + boost)
                applied.append(f"raisedThreshold:{srcIp}=+{boost:.2f}")
                if entry["benignCount"] >= self._learnedThreshold:
                    applied.append(f"learnedSuppression:{srcIp}>{dstIp}:{dstPort}")
            else:
                entry["threatCount"] += 1
                current = self._assetThresholds.get(srcIp, 0.0)
                self._assetThresholds[srcIp] = max(0.0, current - self._thresholdBoost * 2)
                applied.append(f"loweredThreshold:{srcIp}=-{self._thresholdBoost * 2:.2f}")
                self._allowlistedIocs.pop(dstIp, None)

        self._persistFeedback(record)
        return {
            "feedbackId": record.feedbackId,
            "verdict": verdict,
            "applied": applied,
            "assetThreshold": self.assetThreshold(srcIp, 0.0) + 0.0,
        }

    def feedbackStats(self) -> Dict[str, Any]:
        with self._lock:
            history = list(self._feedbackHistory)
        benign = sum(1 for f in history if f.verdict == "benign")
        threat = sum(1 for f in history if f.verdict == "threat")
        byAnalyst: Dict[str, int] = {}
        for f in history:
            byAnalyst[f.analyst] = byAnalyst.get(f.analyst, 0) + 1
        return {
            "totalFeedback": len(history),
            "benign": benign,
            "threat": threat,
            "byAnalyst": byAnalyst,
            "learnedSuppressions": len(self._learnedPairs),
            "adjustedAssets": len(self._assetThresholds),
        }

    def ruleStats(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {"ruleId": r.ruleId, "kind": r.kind, "reason": r.reason,
                 "enabled": r.enabled, "hitCount": r.hitCount}
                for r in self._rules.values()
            ]

    # ------------------------------------------------------------------ #
    @staticmethod
    def _decayFactor(lastSeen: float) -> float:
        age = time.time() - lastSeen
        return 0.5 ** (age / DECAY_HALF_LIFE_SECONDS)

    def _persistFeedback(self, record: FeedbackRecord) -> None:
        if self._redis is None:
            return
        try:
            import json as _json
            self._redis.rpush(
                f"{self._prefix}:feedback",
                _json.dumps({
                    "feedbackId": record.feedbackId, "alertId": record.alertId,
                    "flowId": record.flowId, "srcIp": record.srcIp, "dstIp": record.dstIp,
                    "verdict": record.verdict, "analyst": record.analyst,
                    "note": record.note, "timestamp": record.timestamp,
                }),
            )
        except Exception as exc:
            logger.debug("feedback persist skipped: %s", exc)
