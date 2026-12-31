"""
Features Package
=================
Comprehensive feature handling for encrypted traffic IDS.

Modules:
- featureExtraction: Extract features from raw data
- featureSelection: Select most relevant features
- featureEngineering: Create new engineered features
"""

# Feature Extraction
from .featureExtraction import (
    # Base
    ExtractionConfig,
    ExtractionResult,
    BaseExtractor,
    
    # Statistical
    StatisticalExtractor,
    FlowStatisticalExtractor,
    DistributionExtractor,
    
    # Temporal
    TemporalExtractor,
    InterArrivalTimeExtractor,
    BurstExtractor,
    SessionExtractor,
    
    # Payload
    PayloadExtractor,
    EntropyExtractor as PayloadEntropyExtractor,
    TLSFingerprintExtractor,
    DNSExtractor,
    
    # Flow
    FlowExtractor,
    BidirectionalFlowExtractor,
    TCPFlagsExtractor,
    ConnectionStateExtractor,
    
    # Service
    ExtractorFactory,
    ExtractionPipeline,
    ExtractionService
)

# Feature Selection
from .featureSelection import (
    # Base
    SelectionConfig,
    SelectionResult,
    BaseSelector,
    
    # Filter
    VarianceSelector,
    CorrelationSelector,
    MutualInformationSelector,
    ChiSquareSelector,
    ANOVASelector,
    FilterSelector,
    
    # Wrapper
    RFESelector,
    SFSSelector,
    SBSSelector,
    BorutaSelector,
    WrapperSelector,
    
    # Embedded
    LassoSelector,
    ElasticNetSelector,
    TreeBasedSelector,
    GradientBoostingSelector,
    PermutationImportanceSelector,
    EmbeddedSelector,
    
    # Hybrid
    VotingStrategy,
    HybridConfig,
    FilterWrapperSelector,
    EnsembleSelector,
    StabilitySelector,
    AutoMLSelector,
    HybridSelector,
    
    # Service
    SelectorFactory,
    SelectionStep,
    SelectionPipeline,
    SelectionService
)

# Feature Engineering
from .featureEngineering import (
    # Base
    EngineeringConfig,
    EngineeringResult,
    BaseEngineer,
    
    # Interaction
    PolynomialEngineer,
    InteractionEngineer,
    RatioEngineer,
    CrossFeatureEngineer,
    InteractionSelector,
    
    # Temporal
    WindowEngineer,
    LagEngineer,
    EWMEngineer,
    ChangeRateEngineer,
    TemporalCycleEngineer,
    
    # Statistical
    StatisticalEngineer,
    BinningEngineer,
    OutlierEngineer,
    DistributionEngineer,
    TransformEngineer,
    
    # Domain
    NetworkFlowEngineer,
    ProtocolEngineer,
    TrafficPatternEngineer,
    EntropyEngineer,
    AnomalyIndicatorEngineer,
    
    # Service
    EngineerFactory,
    EngineeringStep,
    EngineeringPipeline,
    EngineeringService
)


__all__ = [
    # ==================
    # Feature Extraction
    # ==================
    # Base
    "ExtractionConfig",
    "ExtractionResult",
    "BaseExtractor",
    
    # Statistical
    "StatisticalExtractor",
    "FlowStatisticalExtractor",
    "DistributionExtractor",
    
    # Temporal
    "TemporalExtractor",
    "InterArrivalTimeExtractor",
    "BurstExtractor",
    "SessionExtractor",
    
    # Payload
    "PayloadExtractor",
    "PayloadEntropyExtractor",
    "TLSFingerprintExtractor",
    "DNSExtractor",
    
    # Flow
    "FlowExtractor",
    "BidirectionalFlowExtractor",
    "TCPFlagsExtractor",
    "ConnectionStateExtractor",
    
    # Service
    "ExtractorFactory",
    "ExtractionPipeline",
    "ExtractionService",
    
    # =================
    # Feature Selection
    # =================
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
    "SelectionService",
    
    # ===================
    # Feature Engineering
    # ===================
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
    "EngineeringService"
]


# Version
__version__ = "1.0.0"


# ==================
# Feature Registry
# ==================
class FeatureRegistry:
    """
    Centralized registry for user selection of feature methods
    Provides simple string-based access to all feature operations
    """
    
    @classmethod
    def get_extractor(cls, method: str, **kwargs):
        """
        Get feature extractor by name (user-friendly)
        
        Args:
            method: Extractor name
                Options: statistical, flow, temporal, payload, tls, dns
            **kwargs: Extractor parameters
            
        Returns:
            Instantiated extractor
            
        Example:
            >>> extractor = FeatureRegistry.get_extractor('statistical')
            >>> features = extractor.extract(data)
        """
        registry = {
            'statistical': StatisticalExtractor,
            'flow': FlowExtractor,
            'temporal': TemporalExtractor,
            'payload': PayloadExtractor,
            'tls': TLSFingerprintExtractor,
            'dns': DNSExtractor,
            'burst': BurstExtractor,
            'session': SessionExtractor
        }
        
        if method.lower() not in registry:
            raise ValueError(f"Unknown extractor: {method}. Available: {list(registry.keys())}")
        
        return registry[method.lower()](**kwargs)
    
    @classmethod
    def get_selector(cls, method: str, **kwargs):
        """
        Get feature selector by name (user-friendly)
        
        Args:
            method: Selector name
                Filter: variance, correlation, mutual_info, chi2, anova
                Wrapper: rfe, sfs, sbs, boruta
                Embedded: lasso, elastic_net, tree, gradient_boosting
                Hybrid: ensemble, stability, automl
            **kwargs: Selector parameters (e.g., k=100)
            
        Returns:
            Instantiated selector
            
        Example:
            >>> selector = FeatureRegistry.get_selector('mutual_info', k=100)
            >>> X_selected = selector.fit_transform(X, y)
        """
        registry = {
            # Filter methods
            'variance': VarianceSelector,
            'correlation': CorrelationSelector,
            'mutual_info': MutualInformationSelector,
            'mi': MutualInformationSelector,
            'chi2': ChiSquareSelector,
            'anova': ANOVASelector,
            'filter': FilterSelector,
            # Wrapper methods
            'rfe': RFESelector,
            'sfs': SFSSelector,
            'sbs': SBSSelector,
            'boruta': BorutaSelector,
            'wrapper': WrapperSelector,
            # Embedded methods
            'lasso': LassoSelector,
            'elastic_net': ElasticNetSelector,
            'tree': TreeBasedSelector,
            'rf': TreeBasedSelector,
            'gradient_boosting': GradientBoostingSelector,
            'xgb': GradientBoostingSelector,
            'permutation': PermutationImportanceSelector,
            'embedded': EmbeddedSelector,
            # Hybrid methods
            'ensemble': EnsembleSelector,
            'stability': StabilitySelector,
            'automl': AutoMLSelector,
            'hybrid': HybridSelector
        }
        
        if method.lower() not in registry:
            raise ValueError(f"Unknown selector: {method}. Available: {list(set(registry.keys()))}")
        
        return registry[method.lower()](**kwargs)
    
    @classmethod
    def get_engineer(cls, method: str, **kwargs):
        """
        Get feature engineer by name (user-friendly)
        
        Args:
            method: Engineer name
                Interaction: polynomial, interaction, ratio
                Temporal: window, lag, ewm, change_rate
                Statistical: binning, transform
                Domain: network_flow, protocol, traffic_pattern, entropy
            **kwargs: Engineer parameters
            
        Returns:
            Instantiated engineer
            
        Example:
            >>> engineer = FeatureRegistry.get_engineer('polynomial', degree=2)
            >>> X_poly = engineer.fit_transform(X)
        """
        registry = {
            # Interaction
            'polynomial': PolynomialEngineer,
            'interaction': InteractionEngineer,
            'ratio': RatioEngineer,
            'cross': CrossFeatureEngineer,
            # Temporal
            'window': WindowEngineer,
            'lag': LagEngineer,
            'ewm': EWMEngineer,
            'change_rate': ChangeRateEngineer,
            'cycle': TemporalCycleEngineer,
            # Statistical
            'statistical': StatisticalEngineer,
            'binning': BinningEngineer,
            'outlier': OutlierEngineer,
            'transform': TransformEngineer,
            # Domain-specific
            'network_flow': NetworkFlowEngineer,
            'protocol': ProtocolEngineer,
            'traffic_pattern': TrafficPatternEngineer,
            'entropy': EntropyEngineer,
            'anomaly': AnomalyIndicatorEngineer
        }
        
        if method.lower() not in registry:
            raise ValueError(f"Unknown engineer: {method}. Available: {list(registry.keys())}")
        
        return registry[method.lower()](**kwargs)
    
    @classmethod
    def list_extractors(cls):
        """List all available feature extractors"""
        return ['statistical', 'flow', 'temporal', 'payload', 'tls', 'dns', 'burst', 'session']
    
    @classmethod
    def list_selectors(cls):
        """List all available feature selectors (unique)"""
        return [
            # Filter
            'variance', 'correlation', 'mutual_info', 'chi2', 'anova',
            # Wrapper
            'rfe', 'sfs', 'sbs', 'boruta',
            # Embedded
            'lasso', 'elastic_net', 'tree', 'gradient_boosting', 'permutation',
            # Hybrid
            'ensemble', 'stability', 'automl', 'hybrid'
        ]
    
    @classmethod
    def list_engineers(cls):
        """List all available feature engineers"""
        return [
            # Interaction
            'polynomial', 'interaction', 'ratio', 'cross',
            # Temporal
            'window', 'lag', 'ewm', 'change_rate', 'cycle',
            # Statistical
            'statistical', 'binning', 'outlier', 'transform',
            # Domain
            'network_flow', 'protocol', 'traffic_pattern', 'entropy', 'anomaly'
        ]


# Add to exports
__all__.append('FeatureRegistry')
