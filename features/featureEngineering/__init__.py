"""
Feature Engineering Package
============================
Comprehensive feature engineering for IDS.

Categories:
- Interaction: Polynomial, ratio, cross-feature
- Temporal: Window, lag, EWM, change rate
- Statistical: Binning, outlier, distribution
- Domain: Network flow, protocol, entropy
"""

# Base engineer
from .baseEngineer import (
    EngineeringConfig,
    EngineeringResult,
    BaseEngineer
)

# Interaction engineers
from .interactionEngineer import (
    PolynomialEngineer,
    InteractionEngineer,
    RatioEngineer,
    CrossFeatureEngineer,
    InteractionSelector
)

# Temporal engineers
from .temporalEngineer import (
    WindowEngineer,
    LagEngineer,
    EWMEngineer,
    ChangeRateEngineer,
    TemporalCycleEngineer
)

# Statistical engineers
from .statisticalEngineer import (
    StatisticalEngineer,
    BinningEngineer,
    OutlierEngineer,
    DistributionEngineer,
    TransformEngineer
)

# Domain engineers
from .domainEngineer import (
    NetworkFlowEngineer,
    ProtocolEngineer,
    TrafficPatternEngineer,
    EntropyEngineer,
    AnomalyIndicatorEngineer
)

# Service layer
from .engineeringService import (
    EngineerFactory,
    EngineeringStep,
    EngineeringPipeline,
    InteractiveCLI,
    EngineeringService
)


__all__ = [
    # Base
    "EngineeringConfig",
    "EngineeringResult",
    "BaseEngineer",
    
    # Interaction
    "PolynomialEngineer",
    "InteractionEngineer",
    "RatioEngineer",
    "CrossFeatureEngineer",
    "InteractionSelector",
    
    # Temporal
    "WindowEngineer",
    "LagEngineer",
    "EWMEngineer",
    "ChangeRateEngineer",
    "TemporalCycleEngineer",
    
    # Statistical
    "StatisticalEngineer",
    "BinningEngineer",
    "OutlierEngineer",
    "DistributionEngineer",
    "TransformEngineer",
    
    # Domain
    "NetworkFlowEngineer",
    "ProtocolEngineer",
    "TrafficPatternEngineer",
    "EntropyEngineer",
    "AnomalyIndicatorEngineer",
    
    # Service
    "EngineerFactory",
    "EngineeringStep",
    "EngineeringPipeline",
    "InteractiveCLI",
    "EngineeringService"
]


# Version
__version__ = "1.0.0"
