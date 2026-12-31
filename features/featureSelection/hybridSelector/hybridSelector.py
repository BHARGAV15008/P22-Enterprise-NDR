"""
Hybrid Feature Selection Module
================================
Combines multiple selection methods for robust feature selection.
"""

from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from enum import Enum

from ..baseSelector import BaseSelector, SelectionConfig, SelectionResult
from ..filterSelector import FilterSelector
from ..wrapperSelector import WrapperSelector
from ..embeddedSelector import EmbeddedSelector


class VotingStrategy(Enum):
    """Voting strategies for combining selections."""
    UNANIMOUS = "unanimous"       # All selectors must agree
    MAJORITY = "majority"         # More than half must select
    WEIGHTED = "weighted"         # Weighted vote by selector importance
    UNION = "union"               # Selected by any selector
    INTERSECTION = "intersection" # Selected by all selectors


@dataclass
class HybridConfig:
    """Configuration for hybrid selection."""
    
    filterMethods: List[str] = field(default_factory=lambda: ["variance", "correlation", "mi"])
    wrapperMethods: List[str] = field(default_factory=lambda: ["rfe"])
    embeddedMethods: List[str] = field(default_factory=lambda: ["tree"])
    votingStrategy: VotingStrategy = VotingStrategy.MAJORITY
    weights: Optional[Dict[str, float]] = None
    nFeatures: Optional[int] = None
    featureRatio: float = 0.5
    randomState: int = 42


class FilterWrapperSelector(BaseSelector):
    """
    Two-stage selection: Filter then Wrapper.
    
    Uses filter methods to reduce features, then wrapper for final selection.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        filterMethod: str = "mi",
        wrapperMethod: str = "rfe",
        prefilterRatio: float = 0.7
    ):
        """
        Initialize Filter-Wrapper selector.
        
        Args:
            config: Selection configuration
            filterMethod: Filter method for pre-selection
            wrapperMethod: Wrapper method for final selection
            prefilterRatio: Ratio of features to keep in filter stage
        """
        super().__init__(config)
        self.filterMethod = filterMethod
        self.wrapperMethod = wrapperMethod
        self.prefilterRatio = prefilterRatio
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FilterWrapperSelector":
        """
        Fit Filter-Wrapper selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        nFeatures = len(X.columns)
        nToSelect = self._determineNFeatures(nFeatures)
        nPrefilter = max(nToSelect, int(nFeatures * self.prefilterRatio))
        
        # Stage 1: Filter selection
        filterConfig = SelectionConfig(
            nFeatures=nPrefilter,
            randomState=self.config.randomState
        )
        filterSelector = FilterSelector(
            method=self.filterMethod,
            config=filterConfig
        )
        XFiltered = filterSelector.fitSelect(X, y)
        
        # Stage 2: Wrapper selection
        wrapperConfig = SelectionConfig(
            nFeatures=nToSelect,
            randomState=self.config.randomState
        )
        wrapperSelector = WrapperSelector(
            method=self.wrapperMethod,
            config=wrapperConfig
        )
        wrapperSelector.fit(XFiltered, y)
        
        self._selectedFeatures = wrapperSelector.getSelectedFeatures()
        
        # Combine rankings
        filterRankings = filterSelector.getFeatureRankings()
        wrapperRankings = wrapperSelector.getFeatureRankings()
        
        self._featureRankings = {}
        for col in X.columns:
            filterScore = filterRankings.get(col, 0)
            wrapperScore = wrapperRankings.get(col, 0)
            self._featureRankings[col] = filterScore * 0.4 + wrapperScore * 0.6
            
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features from both stages."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return f"FilterWrapperSelector({self.filterMethod}->{self.wrapperMethod})"


class EnsembleSelector(BaseSelector):
    """
    Ensemble of multiple selectors with voting.
    
    Combines decisions from multiple selection methods.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        selectors: Optional[List[BaseSelector]] = None,
        votingStrategy: VotingStrategy = VotingStrategy.MAJORITY,
        weights: Optional[List[float]] = None
    ):
        """
        Initialize Ensemble selector.
        
        Args:
            config: Selection configuration
            selectors: List of selectors to use
            votingStrategy: How to combine votes
            weights: Selector weights for weighted voting
        """
        super().__init__(config)
        self.selectors = selectors or []
        self.votingStrategy = votingStrategy
        self.weights = weights
        self._selectorResults: List[List[str]] = []
        
    def addSelector(self, selector: BaseSelector) -> "EnsembleSelector":
        """Add a selector to the ensemble."""
        self.selectors.append(selector)
        return self
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EnsembleSelector":
        """
        Fit Ensemble selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        if not self.selectors:
            # Create default ensemble
            self._createDefaultSelectors()
            
        columns = X.columns.tolist()
        self._selectorResults = []
        allRankings: Dict[str, List[float]] = {col: [] for col in columns}
        
        # Fit each selector
        for selector in self.selectors:
            try:
                selector.fit(X, y)
                selected = selector.getSelectedFeatures()
                self._selectorResults.append(selected)
                
                rankings = selector.getFeatureRankings()
                for col in columns:
                    allRankings[col].append(rankings.get(col, 0))
            except Exception as e:
                print(f"Selector {selector.getName()} failed: {e}")
                self._selectorResults.append([])
                
        # Combine selections based on voting strategy
        self._selectedFeatures = self._applyVoting(columns)
        
        # Calculate combined rankings
        self._featureRankings = {}
        for col in columns:
            if allRankings[col]:
                if self.weights:
                    weightedSum = sum(
                        r * w for r, w in zip(allRankings[col], self.weights)
                    )
                    self._featureRankings[col] = weightedSum / sum(self.weights)
                else:
                    self._featureRankings[col] = np.mean(allRankings[col])
            else:
                self._featureRankings[col] = 0
                
        self._isFitted = True
        return self
    
    def _createDefaultSelectors(self):
        """Create default set of selectors."""
        # Add variety of selectors
        from ..filterSelector import MutualInformationSelector, ANOVASelector
        from ..wrapperSelector import RFESelector
        from ..embeddedSelector import TreeBasedSelector
        
        self.selectors = [
            MutualInformationSelector(self.config),
            ANOVASelector(self.config),
            RFESelector(self.config),
            TreeBasedSelector(self.config)
        ]
    
    def _applyVoting(self, columns: List[str]) -> List[str]:
        """Apply voting strategy to select features."""
        nSelectors = len(self._selectorResults)
        
        if nSelectors == 0:
            return columns[:self._determineNFeatures(len(columns))]
            
        # Count votes for each feature
        votes: Dict[str, int] = {col: 0 for col in columns}
        weightedVotes: Dict[str, float] = {col: 0.0 for col in columns}
        
        for i, selected in enumerate(self._selectorResults):
            weight = self.weights[i] if self.weights and i < len(self.weights) else 1.0
            for col in selected:
                if col in votes:
                    votes[col] += 1
                    weightedVotes[col] += weight
                    
        nToSelect = self._determineNFeatures(len(columns))
        
        if self.votingStrategy == VotingStrategy.UNANIMOUS:
            selected = [col for col, v in votes.items() if v == nSelectors]
        elif self.votingStrategy == VotingStrategy.MAJORITY:
            threshold = nSelectors // 2 + 1
            selected = [col for col, v in votes.items() if v >= threshold]
        elif self.votingStrategy == VotingStrategy.WEIGHTED:
            totalWeight = sum(self.weights) if self.weights else nSelectors
            threshold = totalWeight / 2
            selected = [col for col, v in weightedVotes.items() if v >= threshold]
        elif self.votingStrategy == VotingStrategy.UNION:
            selected = [col for col, v in votes.items() if v > 0]
        elif self.votingStrategy == VotingStrategy.INTERSECTION:
            selected = [col for col, v in votes.items() if v == nSelectors]
        else:
            selected = columns[:nToSelect]
            
        # If too few features, add by vote count
        if len(selected) < nToSelect:
            remaining = [(col, votes[col]) for col in columns if col not in selected]
            remaining.sort(key=lambda x: x[1], reverse=True)
            selected.extend([col for col, _ in remaining[:nToSelect - len(selected)]])
            
        # If too many features, keep top by vote count
        if len(selected) > nToSelect:
            selected = sorted(selected, key=lambda c: votes[c], reverse=True)[:nToSelect]
            
        return selected
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select ensemble-voted features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getSelectorResults(self) -> List[Tuple[str, List[str]]]:
        """Get individual selector results."""
        return [
            (s.getName(), result)
            for s, result in zip(self.selectors, self._selectorResults)
        ]
    
    def getName(self) -> str:
        return f"EnsembleSelector({self.votingStrategy.value})"


class StabilitySelector(BaseSelector):
    """
    Stability-based feature selection.
    
    Selects features that are consistently chosen across subsamples.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        baseSelector: Optional[BaseSelector] = None,
        nBootstrap: int = 100,
        sampleRatio: float = 0.7,
        threshold: float = 0.5
    ):
        """
        Initialize Stability selector.
        
        Args:
            config: Selection configuration
            baseSelector: Base selector to use
            nBootstrap: Number of bootstrap samples
            sampleRatio: Ratio of samples per bootstrap
            threshold: Selection frequency threshold
        """
        super().__init__(config)
        self.baseSelector = baseSelector
        self.nBootstrap = nBootstrap
        self.sampleRatio = sampleRatio
        self.threshold = threshold
        self._stabilityScores: Dict[str, float] = {}
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "StabilitySelector":
        """
        Fit Stability selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        if self.baseSelector is None:
            from ..embeddedSelector import TreeBasedSelector
            self.baseSelector = TreeBasedSelector(self.config)
            
        columns = X.columns.tolist()
        selectionCounts = {col: 0 for col in columns}
        
        nSamples = len(X)
        bootstrapSize = int(nSamples * self.sampleRatio)
        
        for _ in range(self.nBootstrap):
            # Bootstrap sample
            indices = np.random.choice(nSamples, size=bootstrapSize, replace=True)
            XBootstrap = X.iloc[indices]
            yBootstrap = y.iloc[indices]
            
            # Fit selector on bootstrap
            try:
                selector = self._cloneSelector()
                selector.fit(XBootstrap, yBootstrap)
                
                for feature in selector.getSelectedFeatures():
                    if feature in selectionCounts:
                        selectionCounts[feature] += 1
            except Exception:
                continue
                
        # Calculate stability scores
        self._stabilityScores = {
            col: count / self.nBootstrap
            for col, count in selectionCounts.items()
        }
        
        # Select features above threshold
        self._selectedFeatures = [
            col for col, score in self._stabilityScores.items()
            if score >= self.threshold
        ]
        
        # If not enough, take top by stability
        nToSelect = self._determineNFeatures(len(columns))
        if len(self._selectedFeatures) < nToSelect:
            sortedFeatures = sorted(
                self._stabilityScores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            self._selectedFeatures = [f for f, _ in sortedFeatures[:nToSelect]]
            
        self._featureRankings = self._stabilityScores
        
        self._isFitted = True
        return self
    
    def _cloneSelector(self) -> BaseSelector:
        """Clone base selector."""
        import copy
        return copy.deepcopy(self.baseSelector)
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select stable features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getStabilityScores(self) -> Dict[str, float]:
        """Get stability scores."""
        return self._stabilityScores
    
    def getName(self) -> str:
        return "StabilitySelector"


class AutoMLSelector(BaseSelector):
    """
    AutoML-style feature selection.
    
    Automatically tries multiple methods and picks best.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        methods: Optional[List[str]] = None,
        scoringMetric: str = "accuracy",
        cv: int = 5
    ):
        """
        Initialize AutoML selector.
        
        Args:
            config: Selection configuration
            methods: Methods to try
            scoringMetric: Metric for evaluation
            cv: Cross-validation folds
        """
        super().__init__(config)
        self.methods = methods or ["mi", "rfe", "tree", "lasso"]
        self.scoringMetric = scoringMetric
        self.cv = cv
        self._bestMethod: Optional[str] = None
        self._methodScores: Dict[str, float] = {}
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "AutoMLSelector":
        """
        Fit AutoML selector by evaluating multiple methods.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.ensemble import RandomForestClassifier
        
        evaluator = RandomForestClassifier(n_estimators=50, random_state=42)
        nToSelect = self._determineNFeatures(len(X.columns))
        
        bestScore = -np.inf
        bestFeatures: List[str] = []
        self._methodScores = {}
        
        for method in self.methods:
            try:
                # Create selector based on method
                selector = self._createSelector(method, nToSelect)
                XSelected = selector.fitSelect(X, y)
                
                # Evaluate with cross-validation
                scores = cross_val_score(
                    evaluator, XSelected.fillna(0), y,
                    cv=min(self.cv, len(X) // 3),
                    scoring=self.scoringMetric
                )
                meanScore = np.mean(scores)
                
                self._methodScores[method] = meanScore
                
                if meanScore > bestScore:
                    bestScore = meanScore
                    bestFeatures = selector.getSelectedFeatures()
                    self._bestMethod = method
                    self._featureRankings = selector.getFeatureRankings()
                    
            except Exception as e:
                print(f"Method {method} failed: {e}")
                self._methodScores[method] = 0.0
                
        self._selectedFeatures = bestFeatures
        self._isFitted = True
        return self
    
    def _createSelector(self, method: str, nFeatures: int) -> BaseSelector:
        """Create selector by method name."""
        selectorConfig = SelectionConfig(
            nFeatures=nFeatures,
            randomState=self.config.randomState
        )
        
        # Filter methods
        if method in ["variance", "correlation", "mi", "chi2", "anova"]:
            return FilterSelector(method=method, config=selectorConfig)
        # Wrapper methods
        elif method in ["rfe", "sfs", "sbs"]:
            return WrapperSelector(method=method, config=selectorConfig)
        # Embedded methods
        elif method in ["tree", "lasso", "elasticnet", "gb"]:
            return EmbeddedSelector(method=method, config=selectorConfig)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select AutoML-chosen features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getBestMethod(self) -> Optional[str]:
        """Get best performing method."""
        return self._bestMethod
    
    def getMethodScores(self) -> Dict[str, float]:
        """Get all method scores."""
        return self._methodScores
    
    def getName(self) -> str:
        return f"AutoMLSelector(best={self._bestMethod})"


class HybridSelector:
    """
    Combined hybrid selector supporting multiple strategies.
    """
    
    METHODS = {
        "filter_wrapper": FilterWrapperSelector,
        "ensemble": EnsembleSelector,
        "stability": StabilitySelector,
        "automl": AutoMLSelector
    }
    
    def __init__(
        self,
        method: str = "ensemble",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ):
        """
        Initialize hybrid selector.
        
        Args:
            method: Hybrid selection method
            config: Selection configuration
            **kwargs: Method-specific parameters
        """
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")
            
        self.method = method
        self._selector = self.METHODS[method](config, **kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HybridSelector":
        """Fit selector to data."""
        self._selector.fit(X, y)
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features."""
        return self._selector.select(X)
    
    def fitSelect(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Fit and select in one step."""
        return self.fit(X, y).select(X)
    
    def getSelectedFeatures(self) -> List[str]:
        """Get selected features."""
        return self._selector.getSelectedFeatures()
    
    def getFeatureRankings(self) -> Dict[str, float]:
        """Get feature rankings."""
        return self._selector.getFeatureRankings()
    
    @classmethod
    def getAvailableMethods(cls) -> List[str]:
        """Get available hybrid methods."""
        return list(cls.METHODS.keys())
