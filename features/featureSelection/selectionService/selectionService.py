"""
Feature Selection Service Module
=================================
Factory, pipeline, and CLI for feature selection.
"""

from typing import Any, Callable, Dict, List, Optional, Type, Union, Tuple
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from abc import ABC

from ..baseSelector import BaseSelector, SelectionConfig, SelectionResult
from ..filterSelector import (
    VarianceSelector, CorrelationSelector, MutualInformationSelector,
    ChiSquareSelector, ANOVASelector, FilterSelector
)
from ..wrapperSelector import (
    RFESelector, SFSSelector, SBSSelector, BorutaSelector, WrapperSelector
)
from ..embeddedSelector import (
    LassoSelector, ElasticNetSelector, TreeBasedSelector,
    GradientBoostingSelector, PermutationImportanceSelector, EmbeddedSelector
)
from ..hybridSelector import (
    FilterWrapperSelector, EnsembleSelector, StabilitySelector,
    AutoMLSelector, HybridSelector, VotingStrategy
)


class SelectorFactory:
    """
    Factory for creating feature selectors.
    
    Supports registration of custom selectors.
    """
    
    _selectors: Dict[str, Type[BaseSelector]] = {
        # Filter selectors
        "variance": VarianceSelector,
        "correlation": CorrelationSelector,
        "mi": MutualInformationSelector,
        "mutual_information": MutualInformationSelector,
        "chi2": ChiSquareSelector,
        "chi_square": ChiSquareSelector,
        "anova": ANOVASelector,
        
        # Wrapper selectors
        "rfe": RFESelector,
        "sfs": SFSSelector,
        "sequential_forward": SFSSelector,
        "sbs": SBSSelector,
        "sequential_backward": SBSSelector,
        "boruta": BorutaSelector,
        
        # Embedded selectors
        "lasso": LassoSelector,
        "elasticnet": ElasticNetSelector,
        "elastic_net": ElasticNetSelector,
        "tree": TreeBasedSelector,
        "tree_based": TreeBasedSelector,
        "gb": GradientBoostingSelector,
        "gradient_boosting": GradientBoostingSelector,
        "permutation": PermutationImportanceSelector,
        
        # Hybrid selectors
        "filter_wrapper": FilterWrapperSelector,
        "ensemble": EnsembleSelector,
        "stability": StabilitySelector,
        "automl": AutoMLSelector,
    }
    
    @classmethod
    def register(cls, name: str, selectorClass: Type[BaseSelector]) -> None:
        """
        Register a custom selector.
        
        Args:
            name: Selector name
            selectorClass: Selector class
        """
        cls._selectors[name.lower()] = selectorClass
        
    @classmethod
    def create(
        cls,
        name: str,
        config: Optional[SelectionConfig] = None,
        **kwargs
    ) -> BaseSelector:
        """
        Create a selector by name.
        
        Args:
            name: Selector name
            config: Selection configuration
            **kwargs: Additional parameters
            
        Returns:
            Selector instance
        """
        name = name.lower()
        
        if name not in cls._selectors:
            available = ", ".join(cls._selectors.keys())
            raise ValueError(f"Unknown selector: {name}. Available: {available}")
            
        return cls._selectors[name](config, **kwargs)
    
    @classmethod
    def createFromConfig(cls, configDict: Dict[str, Any]) -> BaseSelector:
        """
        Create selector from configuration dictionary.
        
        Args:
            configDict: Configuration dictionary
            
        Returns:
            Configured selector instance
        """
        selectorName = configDict.pop("name", "tree")
        
        # Build SelectionConfig
        configParams = {
            k: v for k, v in configDict.items()
            if k in ["nFeatures", "featureRatio", "threshold", "randomState"]
        }
        config = SelectionConfig(**configParams) if configParams else None
        
        # Remaining params for selector
        selectorParams = {
            k: v for k, v in configDict.items()
            if k not in configParams and k != "name"
        }
        
        return cls.create(selectorName, config, **selectorParams)
    
    @classmethod
    def listSelectors(cls) -> Dict[str, str]:
        """
        List all available selectors.
        
        Returns:
            Dictionary of selector names and descriptions
        """
        descriptions = {
            "variance": "Remove low-variance features",
            "correlation": "Select by correlation with target",
            "mi": "Select by mutual information",
            "chi2": "Chi-square feature selection",
            "anova": "ANOVA F-test selection",
            "rfe": "Recursive Feature Elimination",
            "sfs": "Sequential Forward Selection",
            "sbs": "Sequential Backward Selection",
            "boruta": "Boruta feature selection",
            "lasso": "Lasso regularization selection",
            "elasticnet": "ElasticNet regularization selection",
            "tree": "Tree-based importance selection",
            "gb": "Gradient Boosting importance",
            "permutation": "Permutation importance selection",
            "filter_wrapper": "Two-stage filter then wrapper",
            "ensemble": "Ensemble voting selection",
            "stability": "Stability-based selection",
            "automl": "Automatic method selection"
        }
        return {k: descriptions.get(k, "Custom selector") for k in cls._selectors.keys()}
    
    @classmethod
    def getSelector(cls, name: str) -> Optional[Type[BaseSelector]]:
        """Get selector class by name."""
        return cls._selectors.get(name.lower())


@dataclass
class SelectionStep:
    """A step in the selection pipeline."""
    
    name: str
    selector: BaseSelector
    enabled: bool = True
    storeIntermediateResult: bool = False


class SelectionPipeline:
    """
    Pipeline for chaining multiple feature selectors.
    """
    
    def __init__(self, name: str = "selection_pipeline"):
        """
        Initialize selection pipeline.
        
        Args:
            name: Pipeline name
        """
        self.name = name
        self._steps: List[SelectionStep] = []
        self._intermediateResults: Dict[str, pd.DataFrame] = {}
        self._selectionHistory: List[Dict[str, Any]] = []
        
    def addStep(
        self,
        name: str,
        selector: BaseSelector,
        enabled: bool = True,
        storeIntermediateResult: bool = False
    ) -> "SelectionPipeline":
        """
        Add a selection step.
        
        Args:
            name: Step name
            selector: Selector to use
            enabled: Whether step is active
            storeIntermediateResult: Whether to store result
            
        Returns:
            Self for chaining
        """
        self._steps.append(SelectionStep(
            name=name,
            selector=selector,
            enabled=enabled,
            storeIntermediateResult=storeIntermediateResult
        ))
        return self
    
    def addFilter(
        self,
        method: str = "mi",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ) -> "SelectionPipeline":
        """Add filter selection step."""
        selector = FilterSelector(method=method, config=config, **kwargs)
        return self.addStep(f"filter_{method}", selector)
    
    def addWrapper(
        self,
        method: str = "rfe",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ) -> "SelectionPipeline":
        """Add wrapper selection step."""
        selector = WrapperSelector(method=method, config=config, **kwargs)
        return self.addStep(f"wrapper_{method}", selector)
    
    def addEmbedded(
        self,
        method: str = "tree",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ) -> "SelectionPipeline":
        """Add embedded selection step."""
        selector = EmbeddedSelector(method=method, config=config, **kwargs)
        return self.addStep(f"embedded_{method}", selector)
    
    def addHybrid(
        self,
        method: str = "ensemble",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ) -> "SelectionPipeline":
        """Add hybrid selection step."""
        selector = HybridSelector(method=method, config=config, **kwargs)
        return self.addStep(f"hybrid_{method}", selector._selector)
    
    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Run the selection pipeline.
        
        Args:
            X: Feature DataFrame
            y: Target series
            verbose: Print progress
            
        Returns:
            Selected features DataFrame
        """
        currentX = X.copy()
        self._selectionHistory = []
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
                # Fit and transform
                currentX = step.selector.fitSelect(currentX, y)
                
                selectedFeatures = step.selector.getSelectedFeatures()
                
                # Record history
                self._selectionHistory.append({
                    "step": step.name,
                    "inputFeatures": len(X.columns),
                    "outputFeatures": len(selectedFeatures),
                    "selectedFeatures": selectedFeatures,
                    "rankings": step.selector.getFeatureRankings()
                })
                
                if step.storeIntermediateResult:
                    self._intermediateResults[step.name] = currentX.copy()
                    
                if verbose:
                    print(f"  Output features: {len(currentX.columns)}")
                    
            except Exception as e:
                if verbose:
                    print(f"  Error: {e}")
                continue
                
        return currentX
    
    def getSelectionHistory(self) -> List[Dict[str, Any]]:
        """Get selection history."""
        return self._selectionHistory
    
    def getIntermediateResult(self, stepName: str) -> Optional[pd.DataFrame]:
        """Get intermediate result by step name."""
        return self._intermediateResults.get(stepName)
    
    def removeStep(self, name: str) -> "SelectionPipeline":
        """Remove a step by name."""
        self._steps = [s for s in self._steps if s.name != name]
        return self
    
    def enableStep(self, name: str) -> "SelectionPipeline":
        """Enable a step by name."""
        for step in self._steps:
            if step.name == name:
                step.enabled = True
                break
        return self
    
    def disableStep(self, name: str) -> "SelectionPipeline":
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
    def createDefault(cls, nFeatures: int = 20) -> "SelectionPipeline":
        """
        Create a default selection pipeline.
        
        Args:
            nFeatures: Target number of features
            
        Returns:
            Configured pipeline
        """
        config = SelectionConfig(nFeatures=int(nFeatures * 1.5))
        finalConfig = SelectionConfig(nFeatures=nFeatures)
        
        return cls("default_pipeline") \
            .addFilter("variance", config) \
            .addFilter("correlation", config) \
            .addEmbedded("tree", finalConfig)


class InteractiveCLI:
    """
    Interactive command-line interface for feature selection.
    """
    
    def __init__(self):
        """Initialize interactive CLI."""
        self._config: Dict[str, Any] = {}
        self._selector: Optional[BaseSelector] = None
        
    def run(self) -> Dict[str, Any]:
        """
        Run interactive CLI session.
        
        Returns:
            Configuration dictionary
        """
        print("\n" + "=" * 60)
        print("Feature Selection Configuration")
        print("=" * 60)
        
        # Select method category
        category = self._promptCategory()
        method = self._promptMethod(category)
        nFeatures = self._promptNFeatures()
        
        # Build configuration
        self._config = {
            "category": category,
            "method": method,
            "nFeatures": nFeatures
        }
        
        # Category-specific options
        if category == "filter":
            self._promptFilterOptions(method)
        elif category == "wrapper":
            self._promptWrapperOptions(method)
        elif category == "embedded":
            self._promptEmbeddedOptions(method)
        elif category == "hybrid":
            self._promptHybridOptions(method)
            
        print("\n" + "-" * 40)
        print("Configuration Summary:")
        for key, value in self._config.items():
            print(f"  {key}: {value}")
        print("-" * 40)
        
        return self._config
    
    def _promptCategory(self) -> str:
        """Prompt for selector category."""
        categories = {
            "1": "filter",
            "2": "wrapper",
            "3": "embedded",
            "4": "hybrid"
        }
        
        print("\nSelect category:")
        print("  1. Filter (statistical methods)")
        print("  2. Wrapper (model-based)")
        print("  3. Embedded (regularization)")
        print("  4. Hybrid (combined)")
        
        choice = input("Enter choice [1-4]: ").strip()
        return categories.get(choice, "filter")
    
    def _promptMethod(self, category: str) -> str:
        """Prompt for specific method within category."""
        methods = {
            "filter": {
                "1": "variance",
                "2": "correlation",
                "3": "mi",
                "4": "chi2",
                "5": "anova"
            },
            "wrapper": {
                "1": "rfe",
                "2": "sfs",
                "3": "sbs",
                "4": "boruta"
            },
            "embedded": {
                "1": "lasso",
                "2": "elasticnet",
                "3": "tree",
                "4": "gb",
                "5": "permutation"
            },
            "hybrid": {
                "1": "filter_wrapper",
                "2": "ensemble",
                "3": "stability",
                "4": "automl"
            }
        }
        
        print(f"\nSelect {category} method:")
        categoryMethods = methods.get(category, {})
        
        for key, method in categoryMethods.items():
            print(f"  {key}. {method}")
            
        choice = input("Enter choice: ").strip()
        return categoryMethods.get(choice, list(categoryMethods.values())[0])
    
    def _promptNFeatures(self) -> int:
        """Prompt for number of features."""
        print("\nNumber of features to select:")
        print("  Enter integer for exact count")
        print("  Enter 0 for automatic (ratio-based)")
        
        choice = input("Enter number [default=20]: ").strip()
        try:
            return int(choice) if choice else 20
        except ValueError:
            return 20
    
    def _promptFilterOptions(self, method: str):
        """Prompt for filter-specific options."""
        if method == "variance":
            threshold = input("Variance threshold [0.0]: ").strip()
            self._config["threshold"] = float(threshold) if threshold else 0.0
        elif method == "correlation":
            corrType = input("Correlation type (pearson/spearman/kendall) [pearson]: ").strip()
            self._config["correlationType"] = corrType if corrType else "pearson"
    
    def _promptWrapperOptions(self, method: str):
        """Prompt for wrapper-specific options."""
        if method == "rfe":
            step = input("Step size [1]: ").strip()
            self._config["step"] = int(step) if step else 1
        elif method in ["sfs", "sbs"]:
            cv = input("CV folds [3]: ").strip()
            self._config["cv"] = int(cv) if cv else 3
    
    def _promptEmbeddedOptions(self, method: str):
        """Prompt for embedded-specific options."""
        if method in ["lasso", "elasticnet"]:
            alpha = input("Regularization alpha [1.0]: ").strip()
            self._config["alpha"] = float(alpha) if alpha else 1.0
        elif method in ["tree", "gb"]:
            nEstimators = input("Number of estimators [100]: ").strip()
            self._config["nEstimators"] = int(nEstimators) if nEstimators else 100
    
    def _promptHybridOptions(self, method: str):
        """Prompt for hybrid-specific options."""
        if method == "ensemble":
            strategyChoice = input("Voting (majority/unanimous/weighted/union) [majority]: ").strip()
            self._config["votingStrategy"] = strategyChoice if strategyChoice else "majority"
        elif method == "stability":
            nBootstrap = input("Bootstrap samples [100]: ").strip()
            self._config["nBootstrap"] = int(nBootstrap) if nBootstrap else 100
    
    def createSelector(self) -> BaseSelector:
        """Create selector from configuration."""
        method = self._config.get("method", "tree")
        
        selectorConfig = SelectionConfig(
            nFeatures=self._config.get("nFeatures", 20)
        )
        
        # Extract method-specific params
        kwargs = {k: v for k, v in self._config.items()
                  if k not in ["category", "method", "nFeatures"]}
        
        return SelectorFactory.create(method, selectorConfig, **kwargs)


class SelectionService:
    """
    High-level service for feature selection operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize selection service.
        
        Args:
            config: Service configuration
        """
        self.config = config or {}
        self._factory = SelectorFactory()
        self._history: List[Dict[str, Any]] = []
        
    def select(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        method: str = "tree",
        nFeatures: Optional[int] = None,
        **kwargs
    ) -> SelectionResult:
        """
        Perform feature selection.
        
        Args:
            X: Feature DataFrame
            y: Target series
            method: Selection method
            nFeatures: Number of features to select
            **kwargs: Additional parameters
            
        Returns:
            Selection result
        """
        import time
        startTime = time.time()
        
        # Create configuration
        config = SelectionConfig(
            nFeatures=nFeatures,
            randomState=self.config.get("randomState", 42)
        )
        
        # Create and fit selector
        selector = SelectorFactory.create(method, config, **kwargs)
        XSelected = selector.fitSelect(X, y)
        
        # Build result
        result = SelectionResult(
            selectedFeatures=selector.getSelectedFeatures(),
            featureRankings=selector.getFeatureRankings(),
            nOriginalFeatures=len(X.columns),
            nSelectedFeatures=len(XSelected.columns),
            selectionTime=time.time() - startTime,
            selectorName=selector.getName(),
            metadata={"method": method, **kwargs}
        )
        
        # Record history
        self._history.append({
            "method": method,
            "nFeatures": nFeatures,
            "selectedFeatures": result.selectedFeatures,
            "timestamp": time.time()
        })
        
        return result
    
    def selectWithPipeline(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        pipeline: Optional[SelectionPipeline] = None,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Perform selection using a pipeline.
        
        Args:
            X: Feature DataFrame
            y: Target series
            pipeline: Selection pipeline
            verbose: Print progress
            
        Returns:
            Selected features DataFrame
        """
        if pipeline is None:
            pipeline = SelectionPipeline.createDefault()
            
        return pipeline.run(X, y, verbose)
    
    def compare(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        methods: List[str],
        nFeatures: int = 20
    ) -> pd.DataFrame:
        """
        Compare multiple selection methods.
        
        Args:
            X: Feature DataFrame
            y: Target series
            methods: Methods to compare
            nFeatures: Number of features
            
        Returns:
            Comparison DataFrame
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.ensemble import RandomForestClassifier
        
        evaluator = RandomForestClassifier(n_estimators=50, random_state=42)
        results = []
        
        for method in methods:
            try:
                result = self.select(X, y, method=method, nFeatures=nFeatures)
                
                # Evaluate
                XSelected = X[result.selectedFeatures].fillna(0)
                scores = cross_val_score(evaluator, XSelected, y, cv=5)
                
                results.append({
                    "method": method,
                    "nFeatures": result.nSelectedFeatures,
                    "accuracy": np.mean(scores),
                    "std": np.std(scores),
                    "selectionTime": result.selectionTime
                })
            except Exception as e:
                results.append({
                    "method": method,
                    "nFeatures": 0,
                    "accuracy": 0,
                    "std": 0,
                    "selectionTime": 0,
                    "error": str(e)
                })
                
        return pd.DataFrame(results)
    
    def autoSelect(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        maxFeatures: int = 50
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Automatically select best method and features.
        
        Args:
            X: Feature DataFrame
            y: Target series
            maxFeatures: Maximum features to select
            
        Returns:
            Tuple of selected DataFrame and info dict
        """
        config = SelectionConfig(nFeatures=maxFeatures)
        autoSelector = AutoMLSelector(config)
        
        XSelected = autoSelector.fitSelect(X, y)
        
        info = {
            "bestMethod": autoSelector.getBestMethod(),
            "methodScores": autoSelector.getMethodScores(),
            "selectedFeatures": autoSelector.getSelectedFeatures(),
            "rankings": autoSelector.getFeatureRankings()
        }
        
        return XSelected, info
    
    def interactiveSelect(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Tuple[pd.DataFrame, SelectionResult]:
        """
        Interactive selection with CLI.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Tuple of selected DataFrame and result
        """
        cli = InteractiveCLI()
        config = cli.run()
        
        result = self.select(
            X, y,
            method=config["method"],
            nFeatures=config.get("nFeatures", 20),
            **{k: v for k, v in config.items() if k not in ["category", "method", "nFeatures"]}
        )
        
        return X[result.selectedFeatures], result
    
    def getHistory(self) -> List[Dict[str, Any]]:
        """Get selection history."""
        return self._history
    
    @staticmethod
    def availableMethods() -> Dict[str, str]:
        """Get available selection methods."""
        return SelectorFactory.listSelectors()


# Type alias for convenience
from typing import Tuple
