"""
Feature Engineering Service Module
===================================
Factory, pipeline, and CLI for feature engineering.
"""

from typing import Any, Callable, Dict, List, Optional, Type, Union, Tuple
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
import time

from ..baseEngineer import BaseEngineer, EngineeringConfig, EngineeringResult
from ..interactionEngineer import (
    PolynomialEngineer, InteractionEngineer, RatioEngineer,
    CrossFeatureEngineer, InteractionSelector
)
from ..temporalEngineer import (
    WindowEngineer, LagEngineer, EWMEngineer,
    ChangeRateEngineer, TemporalCycleEngineer
)
from ..statisticalEngineer import (
    StatisticalEngineer, BinningEngineer, OutlierEngineer,
    DistributionEngineer, TransformEngineer
)
from ..domainEngineer import (
    NetworkFlowEngineer, ProtocolEngineer, TrafficPatternEngineer,
    EntropyEngineer, AnomalyIndicatorEngineer
)


class EngineerFactory:
    """
    Factory for creating feature engineers.
    
    Supports registration of custom engineers.
    """
    
    _engineers: Dict[str, Type[BaseEngineer]] = {
        # Interaction engineers
        "polynomial": PolynomialEngineer,
        "interaction": InteractionEngineer,
        "ratio": RatioEngineer,
        "cross": CrossFeatureEngineer,
        "cross_feature": CrossFeatureEngineer,
        "interaction_selector": InteractionSelector,
        
        # Temporal engineers
        "window": WindowEngineer,
        "lag": LagEngineer,
        "ewm": EWMEngineer,
        "ewma": EWMEngineer,
        "change_rate": ChangeRateEngineer,
        "temporal_cycle": TemporalCycleEngineer,
        
        # Statistical engineers
        "statistical": StatisticalEngineer,
        "binning": BinningEngineer,
        "outlier": OutlierEngineer,
        "distribution": DistributionEngineer,
        "transform": TransformEngineer,
        
        # Domain engineers
        "network_flow": NetworkFlowEngineer,
        "protocol": ProtocolEngineer,
        "traffic_pattern": TrafficPatternEngineer,
        "entropy": EntropyEngineer,
        "anomaly": AnomalyIndicatorEngineer,
    }
    
    @classmethod
    def register(cls, name: str, engineerClass: Type[BaseEngineer]) -> None:
        """
        Register a custom engineer.
        
        Args:
            name: Engineer name
            engineerClass: Engineer class
        """
        cls._engineers[name.lower()] = engineerClass
        
    @classmethod
    def create(
        cls,
        name: str,
        config: Optional[EngineeringConfig] = None,
        **kwargs
    ) -> BaseEngineer:
        """
        Create an engineer by name.
        
        Args:
            name: Engineer name
            config: Engineering configuration
            **kwargs: Additional parameters
            
        Returns:
            Engineer instance
        """
        name = name.lower()
        
        if name not in cls._engineers:
            available = ", ".join(cls._engineers.keys())
            raise ValueError(f"Unknown engineer: {name}. Available: {available}")
            
        return cls._engineers[name](config, **kwargs)
    
    @classmethod
    def listEngineers(cls) -> Dict[str, str]:
        """
        List all available engineers.
        
        Returns:
            Dictionary of engineer names and descriptions
        """
        descriptions = {
            "polynomial": "Create polynomial feature combinations",
            "interaction": "Create pairwise feature interactions",
            "ratio": "Create ratio features",
            "cross": "Create cross-feature combinations",
            "interaction_selector": "Select important interactions",
            "window": "Create rolling window features",
            "lag": "Create lag features",
            "ewm": "Create exponentially weighted features",
            "change_rate": "Create rate of change features",
            "temporal_cycle": "Create cyclical time features",
            "statistical": "Create statistical features",
            "binning": "Create binned features",
            "outlier": "Create outlier indicator features",
            "distribution": "Create distribution-based features",
            "transform": "Create mathematical transforms",
            "network_flow": "Create network flow features",
            "protocol": "Create protocol-specific features",
            "traffic_pattern": "Create traffic pattern features",
            "entropy": "Create entropy-based features",
            "anomaly": "Create anomaly indicator features",
        }
        return {k: descriptions.get(k, "Custom engineer") for k in cls._engineers.keys()}
    
    @classmethod
    def getEngineer(cls, name: str) -> Optional[Type[BaseEngineer]]:
        """Get engineer class by name."""
        return cls._engineers.get(name.lower())


@dataclass
class EngineeringStep:
    """A step in the engineering pipeline."""
    
    name: str
    engineer: BaseEngineer
    enabled: bool = True
    storeIntermediateResult: bool = False


class EngineeringPipeline:
    """
    Pipeline for chaining multiple feature engineers.
    """
    
    def __init__(self, name: str = "engineering_pipeline"):
        """
        Initialize engineering pipeline.
        
        Args:
            name: Pipeline name
        """
        self.name = name
        self._steps: List[EngineeringStep] = []
        self._intermediateResults: Dict[str, pd.DataFrame] = {}
        self._engineeringHistory: List[Dict[str, Any]] = []
        
    def addStep(
        self,
        name: str,
        engineer: BaseEngineer,
        enabled: bool = True,
        storeIntermediateResult: bool = False
    ) -> "EngineeringPipeline":
        """
        Add an engineering step.
        
        Args:
            name: Step name
            engineer: Engineer to use
            enabled: Whether step is active
            storeIntermediateResult: Whether to store result
            
        Returns:
            Self for chaining
        """
        self._steps.append(EngineeringStep(
            name=name,
            engineer=engineer,
            enabled=enabled,
            storeIntermediateResult=storeIntermediateResult
        ))
        return self
    
    def addInteraction(
        self,
        method: str = "polynomial",
        config: Optional[EngineeringConfig] = None,
        **kwargs
    ) -> "EngineeringPipeline":
        """Add interaction engineering step."""
        engineer = EngineerFactory.create(method, config, **kwargs)
        return self.addStep(f"interaction_{method}", engineer)
    
    def addTemporal(
        self,
        method: str = "window",
        config: Optional[EngineeringConfig] = None,
        **kwargs
    ) -> "EngineeringPipeline":
        """Add temporal engineering step."""
        engineer = EngineerFactory.create(method, config, **kwargs)
        return self.addStep(f"temporal_{method}", engineer)
    
    def addStatistical(
        self,
        method: str = "statistical",
        config: Optional[EngineeringConfig] = None,
        **kwargs
    ) -> "EngineeringPipeline":
        """Add statistical engineering step."""
        engineer = EngineerFactory.create(method, config, **kwargs)
        return self.addStep(f"statistical_{method}", engineer)
    
    def addDomain(
        self,
        method: str = "network_flow",
        config: Optional[EngineeringConfig] = None,
        **kwargs
    ) -> "EngineeringPipeline":
        """Add domain engineering step."""
        engineer = EngineerFactory.create(method, config, **kwargs)
        return self.addStep(f"domain_{method}", engineer)
    
    def run(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Run the engineering pipeline.
        
        Args:
            X: Feature DataFrame
            y: Target series (optional)
            verbose: Print progress
            
        Returns:
            Engineered features DataFrame
        """
        currentX = X.copy()
        self._engineeringHistory = []
        self._intermediateResults = {}
        
        for step in self._steps:
            if not step.enabled:
                if verbose:
                    print(f"Skipping: {step.name}")
                continue
                
            if verbose:
                print(f"Running: {step.name}")
                print(f"  Input features: {len(currentX.columns)}")
                
            try:
                startTime = time.time()
                
                # Fit and transform
                currentX = step.engineer.fitTransform(currentX, y)
                
                elapsed = time.time() - startTime
                
                # Record history
                self._engineeringHistory.append({
                    "step": step.name,
                    "inputFeatures": len(X.columns),
                    "outputFeatures": len(currentX.columns),
                    "newFeatures": step.engineer.getNewFeatures(),
                    "time": elapsed
                })
                
                if step.storeIntermediateResult:
                    self._intermediateResults[step.name] = currentX.copy()
                    
                if verbose:
                    print(f"  Output features: {len(currentX.columns)}")
                    print(f"  New features: {len(step.engineer.getNewFeatures())}")
                    print(f"  Time: {elapsed:.2f}s")
                    
            except Exception as e:
                if verbose:
                    print(f"  Error: {e}")
                continue
                
        return currentX
    
    def getEngineeringHistory(self) -> List[Dict[str, Any]]:
        """Get engineering history."""
        return self._engineeringHistory
    
    def getIntermediateResult(self, stepName: str) -> Optional[pd.DataFrame]:
        """Get intermediate result by step name."""
        return self._intermediateResults.get(stepName)
    
    def removeStep(self, name: str) -> "EngineeringPipeline":
        """Remove a step by name."""
        self._steps = [s for s in self._steps if s.name != name]
        return self
    
    def enableStep(self, name: str) -> "EngineeringPipeline":
        """Enable a step by name."""
        for step in self._steps:
            if step.name == name:
                step.enabled = True
                break
        return self
    
    def disableStep(self, name: str) -> "EngineeringPipeline":
        """Disable a step by name."""
        for step in self._steps:
            if step.name == name:
                step.enabled = False
                break
        return self
    
    def getSteps(self) -> List[str]:
        """Get list of step names."""
        return [s.name for s in self._steps]
    
    @classmethod
    def createDefault(cls, config: Optional[EngineeringConfig] = None) -> "EngineeringPipeline":
        """
        Create a default engineering pipeline.
        
        Args:
            config: Engineering configuration
            
        Returns:
            Configured pipeline
        """
        return cls("default_pipeline") \
            .addStatistical("statistical", config) \
            .addTemporal("window", config) \
            .addDomain("traffic_pattern", config)
    
    @classmethod
    def createNetworkPipeline(cls, config: Optional[EngineeringConfig] = None) -> "EngineeringPipeline":
        """
        Create a network traffic focused pipeline.
        
        Args:
            config: Engineering configuration
            
        Returns:
            Configured pipeline
        """
        return cls("network_pipeline") \
            .addDomain("network_flow", config) \
            .addDomain("protocol", config) \
            .addDomain("traffic_pattern", config) \
            .addDomain("entropy", config) \
            .addDomain("anomaly", config)


class InteractiveCLI:
    """
    Interactive command-line interface for feature engineering.
    """
    
    def __init__(self):
        """Initialize interactive CLI."""
        self._config: Dict[str, Any] = {}
        self._engineers: List[str] = []
        
    def run(self) -> Dict[str, Any]:
        """
        Run interactive CLI session.
        
        Returns:
            Configuration dictionary
        """
        print("\n" + "=" * 60)
        print("Feature Engineering Configuration")
        print("=" * 60)
        
        # Select categories
        categories = self._promptCategories()
        
        # Select specific engineers per category
        self._engineers = []
        for category in categories:
            engineers = self._promptEngineers(category)
            self._engineers.extend(engineers)
            
        # Additional options
        maxFeatures = self._promptMaxFeatures()
        
        self._config = {
            "categories": categories,
            "engineers": self._engineers,
            "maxNewFeatures": maxFeatures
        }
        
        print("\n" + "-" * 40)
        print("Configuration Summary:")
        print(f"  Categories: {categories}")
        print(f"  Engineers: {self._engineers}")
        print(f"  Max New Features: {maxFeatures}")
        print("-" * 40)
        
        return self._config
    
    def _promptCategories(self) -> List[str]:
        """Prompt for engineering categories."""
        categories = {
            "1": "interaction",
            "2": "temporal",
            "3": "statistical",
            "4": "domain"
        }
        
        print("\nSelect categories (comma-separated):")
        print("  1. Interaction (polynomial, ratio, cross)")
        print("  2. Temporal (window, lag, ewm)")
        print("  3. Statistical (binning, outlier, transform)")
        print("  4. Domain (network, protocol, entropy)")
        
        choice = input("Enter choices [1,2,3,4]: ").strip()
        
        selected = []
        for c in choice.split(","):
            c = c.strip()
            if c in categories:
                selected.append(categories[c])
                
        return selected if selected else ["statistical", "domain"]
    
    def _promptEngineers(self, category: str) -> List[str]:
        """Prompt for specific engineers in a category."""
        engineersByCategory = {
            "interaction": ["polynomial", "interaction", "ratio", "cross"],
            "temporal": ["window", "lag", "ewm", "change_rate"],
            "statistical": ["statistical", "binning", "outlier", "transform"],
            "domain": ["network_flow", "protocol", "traffic_pattern", "entropy", "anomaly"]
        }
        
        available = engineersByCategory.get(category, [])
        
        print(f"\nSelect {category} engineers (comma-separated):")
        for i, eng in enumerate(available, 1):
            print(f"  {i}. {eng}")
        print(f"  a. All")
        
        choice = input("Enter choices: ").strip().lower()
        
        if choice == "a" or choice == "all":
            return available
            
        selected = []
        for c in choice.split(","):
            c = c.strip()
            try:
                idx = int(c) - 1
                if 0 <= idx < len(available):
                    selected.append(available[idx])
            except ValueError:
                if c in available:
                    selected.append(c)
                    
        return selected if selected else [available[0]]
    
    def _promptMaxFeatures(self) -> int:
        """Prompt for maximum new features."""
        print("\nMaximum new features to create:")
        print("  Enter integer or 0 for unlimited")
        
        choice = input("Enter number [default=500]: ").strip()
        try:
            return int(choice) if choice else 500
        except ValueError:
            return 500
    
    def createPipeline(self) -> EngineeringPipeline:
        """Create pipeline from configuration."""
        config = EngineeringConfig(
            maxNewFeatures=self._config.get("maxNewFeatures", 500)
        )
        
        pipeline = EngineeringPipeline("interactive_pipeline")
        
        for engineer in self._engineers:
            pipeline.addStep(
                engineer,
                EngineerFactory.create(engineer, config)
            )
            
        return pipeline


class EngineeringService:
    """
    High-level service for feature engineering operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize engineering service.
        
        Args:
            config: Service configuration
        """
        self.config = config or {}
        self._factory = EngineerFactory()
        self._history: List[Dict[str, Any]] = []
        
    def engineer(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        method: str = "statistical",
        **kwargs
    ) -> EngineeringResult:
        """
        Perform feature engineering.
        
        Args:
            X: Feature DataFrame
            y: Target series (optional)
            method: Engineering method
            **kwargs: Additional parameters
            
        Returns:
            Engineering result
        """
        startTime = time.time()
        
        # Create configuration
        engConfig = EngineeringConfig(
            maxNewFeatures=self.config.get("maxNewFeatures", 1000)
        )
        
        # Create and fit engineer
        engineer = EngineerFactory.create(method, engConfig, **kwargs)
        XEngineered = engineer.fitTransform(X, y)
        
        # Build result
        result = EngineeringResult(
            originalFeatures=engineer.getOriginalFeatures(),
            newFeatures=engineer.getNewFeatures(),
            allFeatures=XEngineered.columns.tolist(),
            nOriginalFeatures=len(engineer.getOriginalFeatures()),
            nNewFeatures=len(engineer.getNewFeatures()),
            nTotalFeatures=len(XEngineered.columns),
            engineeringTime=time.time() - startTime,
            engineerName=engineer.getName(),
            metadata={"method": method, **kwargs}
        )
        
        # Record history
        self._history.append({
            "method": method,
            "nNewFeatures": result.nNewFeatures,
            "timestamp": time.time()
        })
        
        return result
    
    def engineerWithPipeline(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        pipeline: Optional[EngineeringPipeline] = None,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Perform engineering using a pipeline.
        
        Args:
            X: Feature DataFrame
            y: Target series (optional)
            pipeline: Engineering pipeline
            verbose: Print progress
            
        Returns:
            Engineered features DataFrame
        """
        if pipeline is None:
            pipeline = EngineeringPipeline.createDefault()
            
        return pipeline.run(X, y, verbose)
    
    def autoEngineer(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        targetFeatureCount: int = 100
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Automatically engineer features.
        
        Args:
            X: Feature DataFrame
            y: Target series
            targetFeatureCount: Target total feature count
            
        Returns:
            Tuple of engineered DataFrame and info dict
        """
        config = EngineeringConfig(
            maxNewFeatures=targetFeatureCount - len(X.columns)
        )
        
        # Create comprehensive pipeline
        pipeline = EngineeringPipeline("auto_pipeline") \
            .addStatistical("statistical", config) \
            .addTemporal("window", config) \
            .addDomain("traffic_pattern", config)
        
        XEngineered = pipeline.run(X, y, verbose=False)
        
        info = {
            "originalFeatures": len(X.columns),
            "totalFeatures": len(XEngineered.columns),
            "newFeatures": len(XEngineered.columns) - len(X.columns),
            "history": pipeline.getEngineeringHistory()
        }
        
        return XEngineered, info
    
    def interactiveEngineer(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None
    ) -> Tuple[pd.DataFrame, EngineeringResult]:
        """
        Interactive engineering with CLI.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Tuple of engineered DataFrame and result
        """
        cli = InteractiveCLI()
        config = cli.run()
        
        pipeline = cli.createPipeline()
        XEngineered = pipeline.run(X, y, verbose=True)
        
        result = EngineeringResult(
            originalFeatures=X.columns.tolist(),
            newFeatures=[c for c in XEngineered.columns if c not in X.columns],
            allFeatures=XEngineered.columns.tolist(),
            nOriginalFeatures=len(X.columns),
            nNewFeatures=len(XEngineered.columns) - len(X.columns),
            nTotalFeatures=len(XEngineered.columns),
            engineeringTime=0,
            engineerName="interactive_pipeline"
        )
        
        return XEngineered, result
    
    def getHistory(self) -> List[Dict[str, Any]]:
        """Get engineering history."""
        return self._history
    
    @staticmethod
    def availableMethods() -> Dict[str, str]:
        """Get available engineering methods."""
        return EngineerFactory.listEngineers()


# Type alias
from typing import Tuple
