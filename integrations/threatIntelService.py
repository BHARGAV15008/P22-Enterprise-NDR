"""
Threat Intelligence Enrichment Service (STIX/TAXII, AbuseIPDB, AlienVault OTX local caches).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ThreatIntelMatch:
    """Enrichment result for an IP, SNI domain, or JA4 hash."""

    matched: bool = False
    reputation_score: int = 0  # 0-100
    sources: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "matched": self.matched,
            "reputation_score": self.reputation_score,
            "sources": self.sources,
            "tags": self.tags,
        }


class ThreatIntelService:
    """Local cache lookup for STIX/TAXII, AbuseIPDB, and AlienVault OTX indicators."""

    def __init__(self) -> None:
        self.malicious_ips: Dict[str, Dict[str, Any]] = {
            "185.220.101.42": {"score": 95, "source": "AbuseIPDB+OTX", "tag": "Tor-Exit-C2"},
            "45.155.205.233": {"score": 92, "source": "STIX/TAXII", "tag": "CobaltStrike-TeamServer"},
            "198.51.100.99": {"score": 88, "source": "AlienVault-OTX", "tag": "Exfil-Dropzone"},
        }
        self.malicious_snis: Dict[str, Dict[str, Any]] = {
            "c2-update.evil-cdn.example": {"score": 94, "source": "STIX/TAXII", "tag": "C2-Domain"},
        }
        self.malicious_ja4: Dict[str, Dict[str, Any]] = {
            "t13d1516h2_8daaf6152771_e5627efa2ab1": {"score": 96, "source": "STIX/TAXII", "tag": "CobaltStrike-JA4"},
        }

    def add_indicator(self, kind: str, value: str, score: int, source: str, tag: str) -> None:
        entry = {"score": int(score), "source": source, "tag": tag}
        if kind == "ip":
            self.malicious_ips[value] = entry
        elif kind == "sni":
            self.malicious_snis[value.lower()] = entry
        elif kind == "ja4":
            self.malicious_ja4[value] = entry

    def enrich_flow(self, src_ip: str, dst_ip: str, sni: Optional[str] = None, ja4: Optional[str] = None) -> ThreatIntelMatch:
        sources: List[str] = []
        tags: List[str] = []
        max_score = 0

        for ip in (src_ip, dst_ip):
            if ip in self.malicious_ips:
                hit = self.malicious_ips[ip]
                max_score = max(max_score, hit["score"])
                sources.append(hit["source"])
                tags.append(f"ip:{hit['tag']}")

        if sni and sni.lower() in self.malicious_snis:
            hit = self.malicious_snis[sni.lower()]
            max_score = max(max_score, hit["score"])
            sources.append(hit["source"])
            tags.append(f"sni:{hit['tag']}")

        if ja4 and ja4 in self.malicious_ja4:
            hit = self.malicious_ja4[ja4]
            max_score = max(max_score, hit["score"])
            sources.append(hit["source"])
            tags.append(f"ja4:{hit['tag']}")

        return ThreatIntelMatch(
            matched=max_score > 0,
            reputation_score=max_score,
            sources=sorted(set(sources)),
            tags=tags,
        )
