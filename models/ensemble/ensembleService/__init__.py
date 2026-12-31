"""
Ensemble Service Package
=========================
Factory, Pipeline, and CLI for ensemble models.
"""

from .ensembleService import (
    EnsembleFactory,
    EnsembleComparison,
    EnsembleBuilder,
    EnsemblePipeline,
    VotingEnsemble,
    StackingEnsemble,
    InteractiveCLI,
    EnsembleService
)

__all__ = [
    "EnsembleFactory",
    "EnsembleComparison",
    "EnsembleBuilder",
    "EnsemblePipeline",
    "VotingEnsemble",
    "StackingEnsemble",
    "InteractiveCLI",
    "EnsembleService"
]
