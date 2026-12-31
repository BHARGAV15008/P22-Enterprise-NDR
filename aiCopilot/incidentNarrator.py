"""
Deterministic AI Incident Narrator (on-premises co-pilot)
=========================================================
Generates human-readable investigation storylines for incidents WITHOUT any
external LLM dependency. Used by the legacy NDR engine (``analytics.ndrEngine``)
and the SOC co-pilot endpoint (``/api/v1/copilot/investigate``).

The output object is a dataclass exposing ``to_dict()`` so it serializes the
same way the historical API contract expects:
    storyline = IncidentNarrator().narrate(incident, network_context=...)
    storyline.to_dict()

Contract (restored per FIXES_APPLIED):
    * ``executive_summary``  - one-paragraph SOC executive summary
    * ``remediation_steps``  - exactly three actionable steps
    * MITRE mapping          - normalized technique records
    * snake_case aliases     - exposed on the object and in ``to_dict()``
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_TEMPLATE_BY_KIND = {
    "c2": "periodic command-and-control beaconing",
    "beaconing": "periodic command-and-control beaconing",
    "lateral_movement": "east-west lateral movement",
    "scanning": "internal service discovery",
    "exfiltration": "suspected data exfiltration over an encrypted channel",
    "shadow_ai": "unauthorized AI/LLM service usage",
    "malware": "malware-family TLS fingerprint",
    "anomaly": "behavioral anomaly against the entity baseline",
}

_RECOMMEND_BY_KIND = {
    "c2": "Quarantine the host via SOAR, download the PCAP slice, and pivot on the destination domain in threat intelligence.",
    "lateral_movement": "Isolate the source host, rotate credentials reachable from it, and review remote-service logs on the contacted peer.",
    "scanning": "Confirm authorized vulnerability scanning; otherwise contain the source host and review exposed service surface.",
    "exfiltration": "Contain the host, review DLP records for the identity, and validate the destination domain ownership.",
    "shadow_ai": "Block the AI endpoint at egress or approve it explicitly; review what data the user submitted.",
    "malware": "Contain the host, download forensics PCAP, and hunt the JA4 fingerprint fleet-wide.",
    "anomaly": "Review the entity baseline shift with the asset owner and tune the per-asset threshold.",
}


def _kind_phrase(kind: str) -> str:
    return _TEMPLATE_BY_KIND.get(kind, "suspicious encrypted-network activity")


@dataclass
class InvestigationStoryline:
    """Structured storyline returned by the narrator.

    ``IncidentStory`` is kept as a public alias of this class.
    """

    incidentId: str
    headline: str
    summary: str
    executiveSummary: str = ""
    timeline: List[Dict[str, Any]] = field(default_factory=list)
    entities: List[Dict[str, Any]] = field(default_factory=list)
    mitre: List[Dict[str, Any]] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    remediationSteps: List[str] = field(default_factory=list)
    signals: List[str] = field(default_factory=list)
    severity: str = "medium"
    confidence: float = 0.0
    generatedAt: str = ""
    deterministic: bool = True

    # ---- snake_case aliases (read/write through to the camelCase fields) ----
    @property
    def executive_summary(self) -> str:
        return self.executiveSummary

    @executive_summary.setter
    def executive_summary(self, value: str) -> None:
        self.executiveSummary = value

    @property
    def remediation_steps(self) -> List[str]:
        return self.remediationSteps

    @remediation_steps.setter
    def remediation_steps(self, value: List[str]) -> None:
        self.remediationSteps = value

    @property
    def incident_id(self) -> str:
        return self.incidentId

    @property
    def generated_at(self) -> str:
        return self.generatedAt

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incidentId,
            "headline": self.headline,
            "summary": self.summary,
            "executive_summary": self.executiveSummary,
            "timeline": self.timeline,
            "entities": self.entities,
            "mitre": self.mitre,
            "mitre_techniques": self.mitre,
            "recommendations": self.recommendations,
            "remediation_steps": self.remediationSteps,
            "signals": self.signals,
            "severity": self.severity,
            "confidence": round(self.confidence, 3),
            "generated_at": self.generatedAt,
            "deterministic": self.deterministic,
        }


# Public alias documented in FIXES_APPLIED.md
IncidentStory = InvestigationStoryline


class IncidentNarrator:
    """Deterministic incident narration (no external services)."""

    def narrate(self, incident: Dict[str, Any],
                network_context: Optional[Dict[str, Any]] = None) -> InvestigationStoryline:
        kind = str(incident.get("kind", incident.get("type", "anomaly"))).lower()
        kindPhrase = _kind_phrase(kind)
        entityIp = (incident.get("entityKey") or incident.get("src_ip")
                    or incident.get("source_ip") or incident.get("host_ip")
                    or "unknown host")
        score = float(incident.get("threat_score", incident.get("confidence", 0.0)) or 0.0)
        certainty = float(incident.get("certainty_score", incident.get("confidence", 0.0)) or 0.0)
        severity = str(incident.get("severity", "medium")).lower()
        signals = [str(s) for s in (incident.get("signals") or [])]
        incidentId = str(incident.get("incident_id", incident.get("incidentId", "INC-UNKNOWN")))

        headline = f"{entityIp}: {kindPhrase}"

        # ---- executive summary (single deterministic paragraph) ----
        hostname = (network_context or {}).get("hostname")
        adUser = (network_context or {}).get("ad_user") or (network_context or {}).get("user")
        vlan = (network_context or {}).get("vlan_id")
        entityLabel = f"{entityIp}" + (f" ({hostname})" if hostname else "")

        summaryParts = [f"{severity.upper()} incident {incidentId} on host {entityLabel}: "
                        f"the platform correlated activity consistent with {kindPhrase} "
                        f"(threat score {score:.0f}/100, certainty {certainty:.0f}%)."]
        if signals:
            summaryParts.append(f"Key signals: {', '.join(signals[:6])}.")
        peers = incident.get("targeted_peers") or incident.get("peers") or []
        if peers:
            summaryParts.append(f"Entities contacted: {', '.join(str(p) for p in peers[:6])}.")
        if incident.get("summary"):
            summaryParts.append(str(incident["summary"]))
        if hostname:
            summaryParts.append(f"The asset resolves to {hostname}.")
        if adUser:
            summaryParts.append(f"Identity context: {adUser}.")
        if vlan is not None:
            summaryParts.append(f"Network segment: VLAN {vlan}.")
        executiveSummary = " ".join(summaryParts)

        # ---- legacy body summary ----
        bodyParts = [f"The platform correlated activity on {entityIp} consistent with {kindPhrase}."]
        if incident.get("summary"):
            bodyParts.append(str(incident["summary"]))
        if hostname:
            bodyParts.append(f"The asset resolves to {hostname}.")
        if adUser:
            bodyParts.append(f"Identity context: {adUser}.")
        summary = " ".join(bodyParts)

        # ---- timeline ----
        timeline = list(incident.get("timeline", []) or [])
        if not timeline and incident.get("created_at"):
            timeline.append({"ts": incident["created_at"], "event": "incident opened"})

        # ---- MITRE mapping (normalized) ----
        mitre = []
        for item in incident.get("mitre", []) or incident.get("mitre_techniques", []) or []:
            if isinstance(item, dict):
                mitre.append({
                    "techniqueId": item.get("techniqueId") or item.get("technique_id", ""),
                    "techniqueName": item.get("techniqueName") or item.get("technique", ""),
                    "tactic": item.get("tactic", ""),
                })
            else:
                mitre.append({"techniqueId": str(item), "techniqueName": "", "tactic": ""})
        mitreIds = incident.get("mitre_ids") or []
        existingIds = {m["techniqueId"] for m in mitre}
        for mid in mitreIds:
            if str(mid) not in existingIds:
                mitre.append({"techniqueId": str(mid), "techniqueName": "", "tactic": ""})
        if not mitre and kind in ("c2", "beaconing"):
            mitre = [{"techniqueId": "T1071", "techniqueName": "Application Layer Protocol",
                      "tactic": "Command and Control"}]

        # ---- exactly three remediation steps ----
        remediationSteps = [
            _RECOMMEND_BY_KIND.get(kind, "Investigate the flagged flow, capture forensics, and record the analyst verdict to tune detection."),
            "Download the Smart PCAP slice for offline confirmation.",
            "Record the analyst verdict — the feedback loop tunes thresholds without retraining.",
        ]

        return InvestigationStoryline(
            incidentId=incidentId,
            headline=headline,
            summary=summary,
            executiveSummary=executiveSummary,
            timeline=timeline[:20],
            entities=[{"ip": entityIp}] + ([{"hostname": hostname}] if hostname else []),
            mitre=mitre[:8],
            recommendations=list(remediationSteps),
            remediationSteps=list(remediationSteps),
            signals=signals,
            severity=severity,
            confidence=max(score, float(incident.get("confidence", 0.0)) or 0.0),
            generatedAt=datetime.now(timezone.utc).isoformat(),
        )


class NLQueryResult:
    """Result of a deterministic natural-language translation."""

    def __init__(self, question: str, intent: str, sql: str,
                 results: List[Dict[str, Any]], explanation: str, recordCount: int,
                 clickhouse_sql: Optional[str] = None) -> None:
        self.question = question
        self.intent = intent
        # ``sql`` kept for backward compatibility; ``clickhouse_sql`` is the
        # canonical deterministic read-only SELECT.
        self.sql = clickhouse_sql if clickhouse_sql is not None else sql
        self.clickhouse_sql = self.sql
        self.results = results
        self.explanation = explanation
        self.recordCount = recordCount

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "intent": self.intent,
            "sql": self.clickhouse_sql,
            "clickhouse_sql": self.clickhouse_sql,
            "results": self.results,
            "explanation": self.explanation,
            "recordsAnalyzed": self.recordCount,
        }


class NLQueryEngine:
    """
    Deterministic natural-language query translation for SOC investigations.

    Produces a **read-only ClickHouse SELECT** from keyword rules:
        east-west / zones / protocol / JA4-entropy / time-window
    """

    _PROTOCOLS = ("tls", "quic", "http", "https", "ssh", "dns", "smb", "rdp", "kerberos", "ldap")

    def translate(self, question: str, records: Optional[List[Dict[str, Any]]] = None) -> "NLQueryResult":
        records = records or []
        q = (question or "").lower()

        conditions: List[str] = []
        intentParts: List[str] = []

        # --- east-west lateral intent ---
        if "east-west" in q or "east west" in q or "east–west" in q:
            conditions.append("is_east_west = 1")
            intentParts.append("east_west")

        # --- source zone: "from Guest VLAN" / "from <zone> zone" ---
        m = re.search(r"from\s+([a-z0-9\-]+)\s+(?:vlan|zone|segment)", q)
        if m:
            conditions.append(f"src_zone = '{m.group(1).title()}'")
            intentParts.append("src_zone")

        # --- destination zone: "to DB servers" / "to <zone> zone" ---
        m = re.search(r"to\s+([a-z0-9\-]+)\s+(?:servers?|hosts?|zone|segment|subnet)", q)
        if m:
            conditions.append(f"dst_zone = '{m.group(1).upper() if len(m.group(1)) <= 4 else m.group(1).title()}'")
            intentParts.append("dst_zone")

        # --- protocol ---
        for proto in self._PROTOCOLS:
            if re.search(rf"\b{proto}\b", q):
                conditions.append(f"protocol = '{proto.upper()}'")
                intentParts.append("protocol")
                break

        # --- JA4 / TLS entropy ---
        if "ja4" in q or "entropy" in q:
            level = "high" if "high" in q else ("medium" if "medium" in q else "low")
            threshold = {"high": 0.75, "medium": 0.5, "low": 0.25}[level]
            conditions.append(f"ja4_entropy >= {threshold}")
            intentParts.append("ja4_entropy")

        # --- time window ---
        m = re.search(r"last\s+(\d+)\s*(h|hour|hours|d|day|days|w|week|weeks)\b", q)
        if m:
            n = int(m.group(1))
            unit = m.group(2).lower()
            chUnit = ("DAY" if unit.startswith("d") else "WEEK" if unit.startswith("w") else "HOUR")
            conditions.append(f"ts >= now() - INTERVAL {n} {chUnit}")
            intentParts.append("time_window")

        selectCols = ("ts, src_ip, dst_ip, src_zone, dst_zone, protocol, "
                      "bytes_out, bytes_in, ja4_entropy, threat_score")
        if conditions:
            where = "\n  AND ".join(conditions)
            clickhouseSql = (
                f"SELECT {selectCols}\n"
                "FROM encrypted_flows\n"
                f"WHERE {where}\n"
                "ORDER BY ts DESC\n"
                "LIMIT 1000"
            )
            intent = "_".join(intentParts) if intentParts else "keyword_query"
            explanation = ("Deterministic keyword translation (" + ", ".join(intentParts)
                           + ") executed as a read-only ClickHouse SELECT.")
        else:
            # ---- legacy in-memory intents when no SQL keywords match ----
            byHost: Dict[str, Dict[str, float]] = {}
            for record in records:
                src = str(record.get("src_ip", record.get("srcIp", "?")))
                entry = byHost.setdefault(src, {"events": 0.0, "score": 0.0})
                entry["events"] += 1
                entry["score"] = max(entry["score"],
                                     float(record.get("threat_score", record.get("threatScore", 0.0)) or 0.0))

            if "top" in q and ("host" in q or "risk" in q):
                intent = "top_hosts_by_risk"
                ranked = sorted(byHost.items(), key=lambda kv: -kv[1]["score"])[:10]
                rows = [{"src_ip": ip, "max_threat_score": round(v["score"], 3), "events": int(v["events"])}
                        for ip, v in ranked]
                clickhouseSql = ("SELECT src_ip, MAX(threat_score) AS max_threat_score, COUNT() AS events "
                                 "FROM encrypted_flows GROUP BY src_ip ORDER BY max_threat_score DESC LIMIT 10")
                explanation = "Entities ranked by maximum threat score observed in the recent window."
            elif "beacon" in q:
                intent = "beaconing_events"
                rows = [r for r in records
                        if "beacon" in str(r.get("signals", "")).lower()
                        or str(r.get("kind", "")).lower() in ("c2", "beaconing")][:50]
                clickhouseSql = "SELECT * FROM encrypted_flows WHERE match(signals, 'beacon') ORDER BY ts DESC LIMIT 50"
                explanation = "Events whose correlated signals include C2/beaconing."
            elif any(t.count(".") == 3 for t in q.replace(":", " ").split()):
                intent = "filter_by_entity"
                target = next(t for t in q.replace(":", " ").split() if t.count(".") == 3)
                rows = [r for r in records
                        if str(r.get("src_ip", r.get("srcIp", ""))) == target
                        or str(r.get("dst_ip", r.get("dstIp", ""))) == target][:50]
                clickhouseSql = (f"SELECT {selectCols} FROM encrypted_flows "
                                 f"WHERE src_ip = '{target}' OR dst_ip = '{target}' ORDER BY ts DESC LIMIT 50")
                explanation = f"Events involving {target}."
            else:
                intent = "summary"
                rows = [{"total_events": len(records),
                         "unique_sources": len(byHost),
                         "max_score": round(max((v["score"] for v in byHost.values()), default=0.0), 3)}]
                clickhouseSql = ("SELECT COUNT(*) AS total_events, uniq(src_ip) AS unique_sources, "
                                 "MAX(threat_score) AS max_score FROM encrypted_flows")
                explanation = "Overall summary of the analyzed records."

            return NLQueryResult(question, intent, "", rows, explanation, len(records),
                                 clickhouse_sql=clickhouseSql)

        return NLQueryResult(question, intent, "", [], explanation, len(records),
                             clickhouse_sql=clickhouseSql)
