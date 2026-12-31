"""Correlation package — entity-centric threat correlation & enrichment.

Modules:
    entityRiskEngine    : stateful per-entity risk, beaconing/lateral/scanning/
                          exfiltration correlation, attack graph, kill chain.
    mitreMapper         : ATT&CK technique/tactic mapping.
    assetIdentityEngine : passive identity attribution & asset auto-discovery.
    noiseSuppressor     : benign-pattern suppression + analyst feedback loop.
    shadowAiDetector    : unauthorized LLM/GenAI usage & exfiltration detection.
"""

from encryptedTrafficIDS.correlation.entityRiskEngine import (
    CorrelatedIncident,
    EntityBaseline,
    EntityRiskEngine,
)
from encryptedTrafficIDS.correlation.mitreMapper import MitreMapper, TechniqueMatch
from encryptedTrafficIDS.correlation.assetIdentityEngine import (
    AssetIdentity,
    AssetIdentityEngine,
)
from encryptedTrafficIDS.correlation.noiseSuppressor import NoiseSuppressor
from encryptedTrafficIDS.correlation.shadowAiDetector import ShadowAiDetector, ShadowAiFinding

__all__ = [
    "CorrelatedIncident",
    "EntityBaseline",
    "EntityRiskEngine",
    "MitreMapper",
    "TechniqueMatch",
    "AssetIdentity",
    "AssetIdentityEngine",
    "NoiseSuppressor",
    "ShadowAiDetector",
    "ShadowAiFinding",
]
