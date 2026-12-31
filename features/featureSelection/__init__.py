"""
Feature Selection Package
==========================
Comprehensive feature selection methods for IDS.

Categories:
- Filter: Statistical methods (variance, correlation, MI)
- Wrapper: Model-based (RFE, SFS, SBS, Boruta)
- Embedded: Regularization (Lasso, ElasticNet, Tree)
- Hybrid: Combined methods (ensemble, stability, automl)
"""

# Base selector
from .baseSelector import (
    SelectionConfig,
    SelectionResult,
    BaseSelector
)

# Filter selectors
from .filterSelector import (
    VarianceSelector,
    CorrelationSelector,
    MutualInformationSelector,
    ChiSquareSelector,
    ANOVASelector,
    FilterSelector
)

# Wrapper selectors
from .wrapperSelector import (
    RFESelector,
    SFSSelector,
    SBSSelector,
    BorutaSelector,
    WrapperSelector
)

# Embedded selectors
from .embeddedSelector import (
    LassoSelector,
    ElasticNetSelector,
    TreeBasedSelector,
    GradientBoostingSelector,
    PermutationImportanceSelector,
    EmbeddedSelector
)

# Hybrid selectors
from .hybridSelector import (
    VotingStrategy,
    HybridConfig,
    FilterWrapperSelector,
    EnsembleSelector,
    StabilitySelector,
    AutoMLSelector,
    HybridSelector
)

# Service layer
from .selectionService import (
    SelectorFactory,
    SelectionStep,
    SelectionPipeline,
    InteractiveCLI,
    SelectionService
)


__all__ = [
    # Base
    "SelectionConfig",
    "SelectionResult",
    "BaseSelector",
    
    # Filter
    "VarianceSelector",
    "CorrelationSelector",
    "MutualInformationSelector",
    "ChiSquareSelector",
    "ANOVASelector",
    "FilterSelector",
    
    # Wrapper
    "RFESelector",
    "SFSSelector",
    "SBSSelector",
    "BorutaSelector",
    "WrapperSelector",
    
    # Embedded
    "LassoSelector",
    "ElasticNetSelector",
    "TreeBasedSelector",
    "GradientBoostingSelector",
    "PermutationImportanceSelector",
    "EmbeddedSelector",
    
    # Hybrid
    "VotingStrategy",
    "HybridConfig",
    "FilterWrapperSelector",
    "EnsembleSelector",
    "StabilitySelector",
    "AutoMLSelector",
    "HybridSelector",
    
    # Service
    "SelectorFactory",
    "SelectionStep",
    "SelectionPipeline",
    "InteractiveCLI",
    "SelectionService"
]


# Version
__version__ = "1.0.0"
